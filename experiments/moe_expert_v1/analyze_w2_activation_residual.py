"""Activation-conditioned residual analysis for expert-specific TinyMoE w2 inputs.

Unlike w1/w3, the w2 projection receives a different gated intermediate for each
routed expert. This analyzer consumes the expert-specific w2 trace and aggregates
the weighted expert outputs back to token outputs before comparing dense, EAD
factorized and residual-corrected paths.
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

from analyze_activation_residual import apply_activation_residual, fit_activation_residual
from analyze_real_moe_checkpoint import discover_expert_keys
from analyze_real_moe_expert_axis import factor_expert_axis, relative_error


def aggregate_routed_assignments(
    assignment_outputs: torch.Tensor,
    token_ids: torch.Tensor,
    routing_weights: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Weight top-k assignments and sum them into one output per source token."""
    if assignment_outputs.ndim != 2:
        raise ValueError("assignment_outputs must be [assignments, out_features]")
    if token_ids.shape != (assignment_outputs.shape[0],):
        raise ValueError("token_ids must have one entry per assignment")
    if routing_weights.shape != token_ids.shape:
        raise ValueError("routing_weights must have one entry per assignment")
    if token_ids.numel() == 0:
        raise ValueError("at least one routed assignment is required")
    if torch.any(token_ids < 0):
        raise ValueError("token_ids must not contain padding sentinels")
    if not torch.isfinite(routing_weights).all() or torch.any(routing_weights < 0):
        raise ValueError("routing_weights must be finite and non-negative")

    unique_tokens, inverse = torch.unique(
        token_ids.to(torch.long), sorted=True, return_inverse=True
    )
    output = assignment_outputs.new_zeros(
        (unique_tokens.numel(), assignment_outputs.shape[1])
    )
    output.index_add_(
        0,
        inverse,
        assignment_outputs * routing_weights.to(assignment_outputs.dtype).unsqueeze(1),
    )
    return output, unique_tokens


def dense_w2_assignment_outputs(
    inputs: torch.Tensor,
    expert_ids: torch.Tensor,
    bank: torch.Tensor,
) -> torch.Tensor:
    """Grouped dense projection, one weight matrix per expert assignment."""
    if inputs.ndim != 2 or expert_ids.shape != (inputs.shape[0],):
        raise ValueError("inputs and expert_ids have incompatible shapes")
    outputs = inputs.new_zeros((inputs.shape[0], bank.shape[1]))
    for expert_id in range(bank.shape[0]):
        selected = torch.where(expert_ids == expert_id)[0]
        if selected.numel():
            outputs[selected] = inputs[selected] @ bank[expert_id].T
    return outputs


def factorized_w2_assignment_outputs(
    inputs: torch.Tensor,
    expert_ids: torch.Tensor,
    mean16: torch.Tensor,
    coefficients16: torch.Tensor,
    basis16: torch.Tensor,
    out_features: int,
    in_features: int,
) -> torch.Tensor:
    """Apply expert-axis factors directly to expert-specific w2 activations."""
    if inputs.ndim != 2 or expert_ids.shape != (inputs.shape[0],):
        raise ValueError("inputs and expert_ids have incompatible shapes")
    values = inputs.float()
    mean = mean16.float().reshape(out_features, in_features)
    output = values @ mean.T
    rank = coefficients16.shape[1]
    if rank:
        basis = basis16.float().reshape(rank, out_features, in_features)
        latent = torch.einsum("ai,roi->aro", values, basis)
        selected_coefficients = coefficients16.float()[expert_ids.to(torch.long)]
        output = output + torch.einsum("ar,aro->ao", selected_coefficients, latent)
    return output


def corrected_w2_assignment_outputs(
    inputs: torch.Tensor,
    expert_ids: torch.Tensor,
    mean16: torch.Tensor,
    coefficients16: torch.Tensor,
    basis16: torch.Tensor,
    corrections: list[tuple[torch.Tensor | None, torch.Tensor | None]],
    out_features: int,
    in_features: int,
) -> torch.Tensor:
    """Direct EAD output plus each expert's activation-conditioned correction."""
    output = factorized_w2_assignment_outputs(
        inputs, expert_ids, mean16, coefficients16, basis16,
        out_features, in_features
    )
    delta = torch.zeros_like(output)
    for expert_id, (mapping, output_basis) in enumerate(corrections):
        if mapping is None:
            continue
        selected = torch.where(expert_ids == expert_id)[0]
        if selected.numel():
            delta[selected] = apply_activation_residual(
                inputs[selected], mapping, output_basis
            )
    return output + delta


def _load_w2_trace(path: str):
    with np.load(path) as trace:
        required = {
            "w2_activations", "w2_expert_ids", "w2_token_ids",
            "w2_prompt_ids", "w2_routing_weights",
        }
        missing = required - set(trace.files)
        if missing:
            raise ValueError(f"w2 trace is missing arrays: {sorted(missing)}")
        x = torch.from_numpy(np.asarray(trace["w2_activations"], dtype=np.float32))
        expert_ids = torch.from_numpy(np.asarray(trace["w2_expert_ids"], dtype=np.int64))
        token_ids = torch.from_numpy(np.asarray(trace["w2_token_ids"], dtype=np.int64))
        prompt_ids = torch.from_numpy(np.asarray(trace["w2_prompt_ids"], dtype=np.int64))
        route = torch.from_numpy(np.asarray(trace["w2_routing_weights"], dtype=np.float32))
    if x.ndim != 2:
        raise ValueError("w2_activations must be a 2D assignment matrix")
    count = x.shape[0]
    if any(t.shape != (count,) for t in (expert_ids, token_ids, prompt_ids, route)):
        raise ValueError("w2 assignment metadata arrays must all match activation rows")
    if count == 0 or torch.any(token_ids < 0):
        raise ValueError("w2 trace has no valid assignment rows or contains padding IDs")
    if not torch.isfinite(x).all():
        raise ValueError("w2 activations must be finite")
    return x, expert_ids, token_ids, prompt_ids, route


def _median_ms(fn, repeats: int) -> float:
    fn()
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - start) * 1000.0)
    return float(statistics.median(samples))


def run(args):
    entries = discover_expert_keys(args.checkpoint)
    selected = sorted(
        [
            e for e in entries
            if e["layer"] == args.layer and e["projection"] == "w2"
        ],
        key=lambda e: e["expert"],
    )[:args.max_experts]
    if len(selected) != args.max_experts:
        raise RuntimeError(
            f"expected {args.max_experts} layer-{args.layer} w2 experts, found {len(selected)}"
        )

    with safe_open(args.checkpoint, framework="np") as handle:
        arrays = [
            np.asarray(handle.get_tensor(item["key"]), dtype=np.float32)
            for item in selected
        ]
    if len({a.shape for a in arrays}) != 1:
        raise ValueError("expert w2 projection shapes differ")
    bank = torch.from_numpy(np.stack(arrays))
    experts, out_features, in_features = bank.shape

    x, expert_ids, token_ids, prompt_ids, route = _load_w2_trace(args.trace)
    if x.shape[1] != in_features:
        raise ValueError(
            f"w2 activation width {x.shape[1]} does not match checkpoint input width {in_features}"
        )
    if torch.any(expert_ids < 0) or torch.any(expert_ids >= experts):
        raise ValueError("w2 trace contains an expert ID outside the selected weight bank")

    train_mask = (
        (prompt_ids >= args.train_prompt_min)
        & (prompt_ids < args.train_prompt_max)
    )
    test_mask = (
        (prompt_ids >= args.test_prompt_min)
        & (prompt_ids < args.test_prompt_max)
    )
    if torch.any(train_mask & test_mask):
        raise ValueError("training and held-out prompt ranges overlap")
    if not torch.any(train_mask) or not torch.any(test_mask):
        raise ValueError("training and held-out prompt filters must both select assignments")

    x_train, e_train, t_train, w_train = (
        x[train_mask], expert_ids[train_mask], token_ids[train_mask], route[train_mask]
    )
    x_test, e_test, t_test, w_test = (
        x[test_mask], expert_ids[test_mask], token_ids[test_mask], route[test_mask]
    )

    train_counts = torch.bincount(e_train, minlength=experts)
    test_counts = torch.bincount(e_test, minlength=experts)
    per_expert_coverage = [
        {
            "expert": expert_id,
            "train_assignments": int(train_counts[expert_id]),
            "heldout_assignments": int(test_counts[expert_id]),
            "train_router_weight_sum": float(w_train[e_train == expert_id].sum()),
            "heldout_router_weight_sum": float(w_test[e_test == expert_id].sum()),
            "validated": bool(
                train_counts[expert_id] >= args.min_expert_assignments
                and test_counts[expert_id] >= args.min_expert_assignments
            ),
        }
        for expert_id in range(experts)
    ]

    dense_train_assignments = dense_w2_assignment_outputs(x_train, e_train, bank)
    dense_test_assignments = dense_w2_assignment_outputs(x_test, e_test, bank)
    dense_train, train_tokens = aggregate_routed_assignments(
        dense_train_assignments, t_train, w_train
    )
    dense_test, test_tokens = aggregate_routed_assignments(
        dense_test_assignments, t_test, w_test
    )

    reconstructed, mean16, coeff16, basis16 = factor_expert_axis(
        bank, args.base_rank
    )
    base_train_assignments = factorized_w2_assignment_outputs(
        x_train, e_train, mean16, coeff16, basis16, out_features, in_features
    )
    base_test_assignments = factorized_w2_assignment_outputs(
        x_test, e_test, mean16, coeff16, basis16, out_features, in_features
    )
    base_train, _ = aggregate_routed_assignments(
        base_train_assignments, t_train, w_train
    )
    base_test, _ = aggregate_routed_assignments(
        base_test_assignments, t_test, w_test
    )

    base_storage = (
        mean16.numel() + coeff16.numel() + basis16.numel()
    ) * 2
    dense_fp16_storage = bank.numel() * 2
    residual_cases = []

    for residual_rank in args.residual_ranks:
        corrections = []
        per_expert_fit = []
        for expert_id in range(experts):
            selected_train = torch.where(e_train == expert_id)[0]
            if selected_train.numel() < args.min_expert_assignments:
                corrections.append((None, None))
                per_expert_fit.append({
                    "expert": expert_id,
                    "train_assignments": int(selected_train.numel()),
                    "effective_rank": 0,
                    "correction_fitted": False,
                })
                continue

            xe = x_train[selected_train]
            ids = torch.full((xe.shape[0],), expert_id, dtype=torch.long)
            exact = xe @ bank[expert_id].T
            base = factorized_w2_assignment_outputs(
                xe, ids, mean16, coeff16, basis16, out_features, in_features
            )
            mapping, output_basis = fit_activation_residual(
                xe,
                exact - base,
                residual_rank,
                args.ridge,
                w_train[selected_train],
            )
            corrections.append((mapping, output_basis))
            per_expert_fit.append({
                "expert": expert_id,
                "train_assignments": int(selected_train.numel()),
                "effective_rank": 0 if mapping is None else int(mapping.shape[1]),
                "correction_fitted": mapping is not None,
            })

        residual_storage = sum(
            0 if mapping is None else (mapping.numel() + basis.numel()) * 2
            for mapping, basis in corrections
        )
        train_assignments = corrected_w2_assignment_outputs(
            x_train, e_train, mean16, coeff16, basis16,
            corrections, out_features, in_features
        )
        test_assignments = corrected_w2_assignment_outputs(
            x_test, e_test, mean16, coeff16, basis16,
            corrections, out_features, in_features
        )
        corrected_train, _ = aggregate_routed_assignments(
            train_assignments, t_train, w_train
        )
        corrected_test, _ = aggregate_routed_assignments(
            test_assignments, t_test, w_test
        )

        dense_ms = _median_ms(
            lambda: aggregate_routed_assignments(
                dense_w2_assignment_outputs(x_test, e_test, bank), t_test, w_test
            ),
            args.repeats,
        )
        base_ms = _median_ms(
            lambda: aggregate_routed_assignments(
                factorized_w2_assignment_outputs(
                    x_test, e_test, mean16, coeff16, basis16,
                    out_features, in_features
                ),
                t_test, w_test,
            ),
            args.repeats,
        )
        corrected_ms = _median_ms(
            lambda: aggregate_routed_assignments(
                corrected_w2_assignment_outputs(
                    x_test, e_test, mean16, coeff16, basis16,
                    corrections, out_features, in_features
                ),
                t_test, w_test,
            ),
            args.repeats,
        )

        residual_cases.append({
            "residual_rank": residual_rank,
            "base_rank": args.base_rank,
            "base_only_train_token_output_relative_error": relative_error(dense_train, base_train),
            "base_only_heldout_token_output_relative_error": relative_error(dense_test, base_test),
            "corrected_train_token_output_relative_error": relative_error(dense_train, corrected_train),
            "corrected_heldout_token_output_relative_error": relative_error(dense_test, corrected_test),
            "residual_storage_bytes_fp16": residual_storage,
            "base_storage_bytes_fp16": base_storage,
            "total_storage_bytes_fp16": base_storage + residual_storage,
            "dense_fp16_storage_bytes": dense_fp16_storage,
            "storage_ratio_vs_dense_fp16": dense_fp16_storage / max(base_storage + residual_storage, 1),
            "dense_grouped_median_ms": dense_ms,
            "factorized_median_ms": base_ms,
            "corrected_median_ms": corrected_ms,
            "corrected_speed_ratio_vs_dense": dense_ms / max(corrected_ms, 1e-12),
            "per_expert_calibration": per_expert_fit,
        })

    return {
        "experiment": "TinyMoE expert-specific w2 activation-conditioned residual correction",
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "layer": args.layer,
        "projection": "w2",
        "expert_ids": [item["expert"] for item in selected],
        "expert_bank_shape": list(bank.shape),
        "w2_trace_shape": list(x.shape),
        "train_prompt_range_exclusive": [args.train_prompt_min, args.train_prompt_max],
        "heldout_prompt_range_exclusive": [args.test_prompt_min, args.test_prompt_max],
        "train_assignment_count": int(x_train.shape[0]),
        "heldout_assignment_count": int(x_test.shape[0]),
        "train_token_count": int(torch.unique(t_train).numel()),
        "heldout_token_count": int(torch.unique(t_test).numel()),
        "expert_coverage": per_expert_coverage,
        "coverage_complete": all(item["validated"] for item in per_expert_coverage),
        "minimum_assignments_per_expert_and_split": args.min_expert_assignments,
        "base_method": "Expert-axis decomposition applied directly to each expert-specific w2 gated input",
        "base_rank": args.base_rank,
        "residual_rank_cases": residual_cases,
        "warning": (
            "Projection-level CPU analysis only. Expert coverage is explicitly reported; "
            "this is not an end-to-end model quality or inference speed claim."
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--trace", required=True)
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--max-experts", type=int, default=8)
    parser.add_argument("--base-rank", type=int, default=2)
    parser.add_argument("--residual-ranks", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    parser.add_argument("--train-prompt-min", type=int, default=0)
    parser.add_argument("--train-prompt-max", type=int, default=8)
    parser.add_argument("--test-prompt-min", type=int, default=8)
    parser.add_argument("--test-prompt-max", type=int, default=12)
    parser.add_argument("--min-expert-assignments", type=int, default=4)
    parser.add_argument("--ridge", type=float, default=1e-4)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--output", default="real_tinymoe_w2_activation_residual.json")
    args = parser.parse_args()
    if args.layer < 0 or args.max_experts < 2:
        parser.error("layer must be non-negative and max-experts at least two")
    if not 1 <= args.base_rank < args.max_experts:
        parser.error("base-rank must be between 1 and max-experts-1")
    if args.min_expert_assignments < 1 or args.repeats < 1 or args.threads < 1:
        parser.error("minimum assignments, repeats and threads must be positive")
    if args.train_prompt_min < 0 or args.train_prompt_max <= args.train_prompt_min:
        parser.error("invalid training prompt range")
    if args.test_prompt_min < 0 or args.test_prompt_max <= args.test_prompt_min:
        parser.error("invalid held-out prompt range")
    if args.train_prompt_min < args.test_prompt_max and args.test_prompt_min < args.train_prompt_max:
        parser.error("training and held-out prompt ranges must not overlap")
    if not args.residual_ranks or any(rank < 1 for rank in args.residual_ranks):
        parser.error("residual ranks must be positive")
    torch.set_num_threads(args.threads)
    result = run(args)
    rendered = json.dumps(result, indent=2)
    print(rendered)
    Path(args.output).write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

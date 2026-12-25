"""Validation-driven per-layer selector for TinyMoE w2 representations.

Calibration data fits expert-axis factors and activation-conditioned residuals.
Validation data alone chooses the smallest candidate within a configured output
error budget. Final held-out data is touched only after selection; it measures
whether the selected representation generalizes. If calibration/validation
coverage is insufficient or no compressed candidate passes validation, the
selector chooses the exact dense FP16 fallback for that layer.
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
    if assignment_outputs.ndim != 2:
        raise ValueError("assignment_outputs must be [assignments,out_features]")
    if token_ids.shape != (assignment_outputs.shape[0],):
        raise ValueError("token IDs must match assignment rows")
    if routing_weights.shape != token_ids.shape:
        raise ValueError("router weights must match assignment rows")
    if token_ids.numel() == 0 or torch.any(token_ids < 0):
        raise ValueError("assignment token IDs must be nonempty and nonnegative")
    if not torch.isfinite(routing_weights).all() or torch.any(routing_weights < 0):
        raise ValueError("router weights must be finite and nonnegative")

    unique_tokens, inverse = torch.unique(
        token_ids.to(torch.long), sorted=True, return_inverse=True
    )
    output = assignment_outputs.new_zeros(
        (unique_tokens.numel(), assignment_outputs.shape[1])
    )
    output.index_add_(
        0,
        inverse,
        assignment_outputs
        * routing_weights.to(assignment_outputs.dtype).unsqueeze(1),
    )
    return output, unique_tokens


def dense_w2_assignment_outputs(
    inputs: torch.Tensor,
    expert_ids: torch.Tensor,
    bank: torch.Tensor,
) -> torch.Tensor:
    if inputs.ndim != 2 or expert_ids.shape != (inputs.shape[0],):
        raise ValueError("inputs and expert IDs have incompatible shapes")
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
    values = inputs.float()
    mean = mean16.float().reshape(out_features, in_features)
    output = values @ mean.T
    rank = coefficients16.shape[1]
    if rank:
        basis = basis16.float().reshape(rank, out_features, in_features)
        latent = torch.einsum("ai,roi->aro", values, basis)
        output = output + torch.einsum(
            "ar,aro->ao", coefficients16.float()[expert_ids.long()], latent
        )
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


def _median_ms(fn, repeats: int) -> float:
    fn()
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - start) * 1000.0)
    return float(statistics.median(samples))


def _coverage(expert_ids: torch.Tensor, experts: int, minimum: int) -> dict:
    counts = torch.bincount(expert_ids.long(), minlength=experts)
    entries = [
        {"expert": e, "assignments": int(counts[e]), "covered": bool(counts[e] >= minimum)}
        for e in range(experts)
    ]
    return {
        "complete": all(row["covered"] for row in entries),
        "minimum_assignments": minimum,
        "experts": entries,
    }


def _aggregate(split: dict, outputs: torch.Tensor):
    return aggregate_routed_assignments(
        outputs, split["token_ids"], split["routing_weights"]
    )


def _fit_candidate(
    bank: torch.Tensor,
    calibration: dict,
    validation: dict,
    *,
    base_rank: int,
    residual_rank: int,
    minimum_assignments: int,
    ridge: float,
) -> dict:
    experts, out_features, in_features = bank.shape
    _, mean16, coefficients16, basis16 = factor_expert_axis(bank, base_rank)

    corrections: list[tuple[torch.Tensor | None, torch.Tensor | None]] = []
    per_expert_fit = []
    for expert_id in range(experts):
        selected = torch.where(calibration["expert_ids"] == expert_id)[0]
        if selected.numel() < minimum_assignments:
            corrections.append((None, None))
            per_expert_fit.append({
                "expert": expert_id,
                "calibration_assignments": int(selected.numel()),
                "effective_residual_rank": 0,
                "fitted": False,
            })
            continue

        expert_inputs = calibration["inputs"][selected]
        expert_ids = torch.full(
            (expert_inputs.shape[0],), expert_id, dtype=torch.long
        )
        exact = expert_inputs @ bank[expert_id].T
        base = factorized_w2_assignment_outputs(
            expert_inputs, expert_ids, mean16, coefficients16, basis16,
            out_features, in_features
        )
        mapping, output_basis = fit_activation_residual(
            expert_inputs,
            exact - base,
            residual_rank,
            ridge,
            calibration["routing_weights"][selected],
        )
        corrections.append((mapping, output_basis))
        per_expert_fit.append({
            "expert": expert_id,
            "calibration_assignments": int(selected.numel()),
            "effective_residual_rank": 0 if mapping is None else int(mapping.shape[1]),
            "fitted": mapping is not None,
        })

    base_storage = (
        mean16.numel() + coefficients16.numel() + basis16.numel()
    ) * 2
    residual_storage = sum(
        0 if mapping is None else (mapping.numel() + output_basis.numel()) * 2
        for mapping, output_basis in corrections
    )

    val_assignments = corrected_w2_assignment_outputs(
        validation["inputs"],
        validation["expert_ids"],
        mean16, coefficients16, basis16, corrections,
        out_features, in_features
    )
    val_output, val_tokens = _aggregate(validation, val_assignments)
    dense_val_assignments = dense_w2_assignment_outputs(
        validation["inputs"], validation["expert_ids"], bank
    )
    dense_val_output, dense_tokens = _aggregate(validation, dense_val_assignments)
    if not torch.equal(val_tokens, dense_tokens):
        raise RuntimeError("candidate and dense validation token order differs")
    validation_error = relative_error(dense_val_output, val_output)

    total_storage = base_storage + residual_storage
    return {
        "base_rank": base_rank,
        "residual_rank_requested": residual_rank,
        "validation_output_relative_error": validation_error,
        "base_storage_bytes_fp16": base_storage,
        "residual_storage_bytes_fp16": residual_storage,
        "total_storage_bytes_fp16": total_storage,
        "storage_ratio_vs_dense_fp16": (
            bank.numel() * 2 / max(total_storage, 1)
        ),
        "per_expert_fit": per_expert_fit,
        "_mean16": mean16,
        "_coefficients16": coefficients16,
        "_basis16": basis16,
        "_corrections": corrections,
    }


def select_representation(
    bank: torch.Tensor,
    calibration: dict,
    validation: dict,
    final_test: dict,
    *,
    base_ranks: list[int],
    residual_ranks: list[int],
    minimum_assignments: int,
    maximum_validation_error: float,
    ridge: float = 1e-4,
    repeats: int = 3,
) -> dict:
    """Select using calibration+validation only, then touch final_test."""
    experts, out_features, in_features = bank.shape
    dense_storage = bank.numel() * 2
    calibration_coverage = _coverage(
        calibration["expert_ids"], experts, minimum_assignments
    )
    validation_coverage = _coverage(
        validation["expert_ids"], experts, minimum_assignments
    )
    final_coverage = _coverage(final_test["expert_ids"], experts, minimum_assignments
    )

    candidate_reports = []
    passing_candidates = []
    rejection_reasons = []
    if not calibration_coverage["complete"]:
        rejection_reasons.append("incomplete_calibration_expert_coverage")
    if not validation_coverage["complete"]:
        rejection_reasons.append("incomplete_validation_expert_coverage")

    # Never fit or score a candidate on final_test before validation selection.
    if calibration_coverage["complete"] and validation_coverage["complete"]:
        for base_rank in base_ranks:
            if not 1 <= base_rank < experts:
                raise ValueError(
                    f"base rank {base_rank} must be between 1 and {experts - 1}"
                )
            for residual_rank in residual_ranks:
                candidate = _fit_candidate(
                    bank, calibration, validation,
                    base_rank=base_rank,
                    residual_rank=residual_rank,
                    minimum_assignments=minimum_assignments,
                    ridge=ridge,
                )
                passes_error = (
                    candidate["validation_output_relative_error"]
                    <= maximum_validation_error
                )
                passes_storage = candidate["total_storage_bytes_fp16"] < dense_storage
                report = {
                    key: value for key, value in candidate.items()
                    if not key.startswith("_")
                }
                report["passes_validation_error_budget"] = passes_error
                report["smaller_than_dense_fp16"] = passes_storage
                report["eligible"] = passes_error and passes_storage
                candidate_reports.append(report)
                if report["eligible"]:
                    candidate["_candidate_report"] = report
                    passing_candidates.append(candidate)

    selected = None
    if passing_candidates:
        selected = min(
            passing_candidates,
            key=lambda item: (
                item["total_storage_bytes_fp16"],
                item["validation_output_relative_error"],
                item["base_rank"],
                item["residual_rank_requested"],
            ),
        )

    # Only after selection is fixed do we inspect final-test coverage or outputs.
    final_coverage = _coverage(
        final_test["expert_ids"], experts, minimum_assignments
    )
    dense_final_assignments = dense_w2_assignment_outputs(
        final_test["inputs"], final_test["expert_ids"], bank
    )
    dense_final_output, final_tokens = _aggregate(
        final_test, dense_final_assignments
    )

    def dense_final():
        assignments = dense_w2_assignment_outputs(
            final_test["inputs"], final_test["expert_ids"], bank
        )
        return _aggregate(final_test, assignments)[0]

    if selected is None:
        selected_mode = "dense_fp16_fallback"
        selected_final_output = dense_final_output
        selected_storage = dense_storage
        selected_parameters = None

        def selected_final():
            return dense_final()
    else:
        selected_mode = "factorized_plus_activation_residual"
        selected_final_assignments = corrected_w2_assignment_outputs(
            final_test["inputs"],
            final_test["expert_ids"],
            selected["_mean16"],
            selected["_coefficients16"],
            selected["_basis16"],
            selected["_corrections"],
            out_features,
            in_features,
        )
        selected_final_output, selected_tokens = _aggregate(
            final_test, selected_final_assignments
        )
        if not torch.equal(final_tokens, selected_tokens):
            raise RuntimeError("selected and dense final-test token order differs")
        selected_storage = selected["total_storage_bytes_fp16"]
        selected_parameters = {
            key: selected[key]
            for key in (
                "base_rank", "residual_rank_requested",
                "validation_output_relative_error",
                "total_storage_bytes_fp16", "storage_ratio_vs_dense_fp16",
                "base_storage_bytes_fp16", "residual_storage_bytes_fp16",
                "per_expert_fit",
            )
        }

        def selected_final():
            assignments = corrected_w2_assignment_outputs(
                final_test["inputs"],
                final_test["expert_ids"],
                selected["_mean16"],
                selected["_coefficients16"],
                selected["_basis16"],
                selected["_corrections"],
                out_features,
                in_features,
            )
            return _aggregate(final_test, assignments)[0]

    final_test_error = relative_error(dense_final_output, selected_final_output)
    dense_ms = _median_ms(dense_final, repeats)
    selected_ms = _median_ms(selected_final, repeats)
    final_test_pass = final_test_error <= maximum_validation_error
    release_recommendation = (
        selected_mode
        if selected is not None and final_test_pass and final_coverage["complete"]
        else "dense_fp16_fallback"
    )

    if selected is None:
        rejection_reasons.append("no_compressed_candidate_passed_validation")
    elif not final_test_pass:
        rejection_reasons.append("selected_candidate_failed_final_test_error_budget")
    if not final_coverage["complete"]:
        rejection_reasons.append("incomplete_final_test_expert_coverage")

    return {
        "selected_mode": selected_mode,
        "release_recommendation": release_recommendation,
        "maximum_validation_error": maximum_validation_error,
        "calibration_coverage": calibration_coverage,
        "validation_coverage": validation_coverage,
        "final_test_coverage": final_coverage,
        "candidate_reports": candidate_reports,
        "selected_candidate": selected_parameters,
        "dense_fp16_storage_bytes": dense_storage,
        "selected_storage_bytes": selected_storage,
        "selected_storage_ratio_vs_dense_fp16": (
            dense_storage / max(selected_storage, 1)
        ),
        "final_test_output_relative_error": final_test_error,
        "final_test_passes_error_budget": final_test_pass,
        "dense_grouped_final_test_median_ms": dense_ms,
        "selected_final_test_median_ms": selected_ms,
        "selected_speed_ratio_vs_dense": dense_ms / max(selected_ms, 1e-12),
        "rejection_reasons": sorted(set(rejection_reasons)),
        "selection_used_final_test": False,
        "release_recommendation_uses_final_test_gate": True,
        "storage_accounting": (
            "FP16 factor and residual tensor payload only; excludes metadata, "
            "alignment, routing tables, temporary buffers and dispatch overhead"
        ),
        "selection_protocol": (
            "fit on calibration only; select minimum-storage candidate on validation; "
            "evaluate the frozen choice once on final held-out prompts"
        ),
        "warning": (
            "Projection-level CPU selection study. No full-model quality or "
            "acceleration claim is implied."
        ),
    }


def _load_splits(trace_path: str, ranges: dict[str, tuple[int, int]]) -> dict:
    with np.load(trace_path) as trace:
        required = {
            "w2_activations", "w2_expert_ids", "w2_token_ids",
            "w2_prompt_ids", "w2_routing_weights",
        }
        missing = required - set(trace.files)
        if missing:
            raise ValueError(f"trace is missing arrays: {sorted(missing)}")
        arrays = {
            "inputs": np.asarray(trace["w2_activations"], dtype=np.float32),
            "expert_ids": np.asarray(trace["w2_expert_ids"], dtype=np.int64),
            "token_ids": np.asarray(trace["w2_token_ids"], dtype=np.int64),
            "prompt_ids": np.asarray(trace["w2_prompt_ids"], dtype=np.int64),
            "routing_weights": np.asarray(trace["w2_routing_weights"], dtype=np.float32),
        }
    count = arrays["inputs"].shape[0]
    if arrays["inputs"].ndim != 2 or any(
        arrays[k].shape != (count,)
        for k in ("expert_ids", "token_ids", "prompt_ids", "routing_weights")
    ):
        raise ValueError("w2 trace arrays have inconsistent shapes")
    if count == 0 or not np.isfinite(arrays["inputs"]).all():
        raise ValueError("w2 trace is empty or contains non-finite activations")
    if not np.isfinite(arrays["routing_weights"]).all():
        raise ValueError("w2 trace contains non-finite routing weights")

    result = {}
    selected_prompt_ids: dict[str, set[int]] = {}
    for name, (start, stop) in ranges.items():
        if start < 0 or stop <= start:
            raise ValueError(f"invalid {name} prompt range")
        mask = (arrays["prompt_ids"] >= start) & (arrays["prompt_ids"] < stop)
        if not np.any(mask):
            raise ValueError(f"{name} prompt range selected no w2 assignments")
        selected_prompt_ids[name] = set(arrays["prompt_ids"][mask].tolist())
        result[name] = {
            key: torch.from_numpy(value[mask].copy())
            for key, value in arrays.items()
            if key != "prompt_ids"
        }
        result[name]["prompt_ids"] = torch.from_numpy(
            arrays["prompt_ids"][mask].copy()
        )
    names = list(selected_prompt_ids)
    for i, left in enumerate(names):
        for right in names[i + 1:]:
            if selected_prompt_ids[left] & selected_prompt_ids[right]:
                raise ValueError(f"{left} and {right} prompt ranges overlap")
    return result


def load_w2_bank(checkpoint: str, layer: int, max_experts: int):
    entries = discover_expert_keys(checkpoint)
    selected = sorted(
        [
            item for item in entries
            if item["layer"] == layer and item["projection"] == "w2"
        ],
        key=lambda item: item["expert"],
    )[:max_experts]
    if len(selected) != max_experts:
        raise RuntimeError(
            f"expected {max_experts} layer-{layer} w2 experts; found {len(selected)}"
        )
    selected_ids = [item["expert"] for item in selected]
    if selected_ids != list(range(max_experts)):
        raise RuntimeError(
            f"expected ordered expert IDs 0..{max_experts - 1}; found {selected_ids}"
        )
    with safe_open(checkpoint, framework="np") as handle:
        arrays = [
            np.asarray(handle.get_tensor(item["key"]), dtype=np.float32)
            for item in selected
        ]
    if len({array.shape for array in arrays}) != 1:
        raise ValueError("expert w2 projection shapes differ")
    return torch.from_numpy(np.stack(arrays)), selected


def run(args):
    torch.set_num_threads(args.threads)
    ranges = {
        "calibration": (args.calibration_min, args.calibration_max),
        "validation": (args.validation_min, args.validation_max),
        "final_test": (args.test_min, args.test_max),
    }
    splits = _load_splits(args.trace, ranges)
    bank, selected_experts = load_w2_bank(
        args.checkpoint, args.layer, args.max_experts
    )
    for name, split in splits.items():
        if split["inputs"].shape[1] != bank.shape[2]:
            raise ValueError(
                f"{name} w2 activation width does not match checkpoint w2 input width"
            )
        if torch.any(split["expert_ids"] < 0) or torch.any(
            split["expert_ids"] >= bank.shape[0]
        ):
            raise ValueError(f"{name} split contains invalid expert IDs")

    report = select_representation(
        bank,
        splits["calibration"],
        splits["validation"],
        splits["final_test"],
        base_ranks=args.base_ranks,
        residual_ranks=args.residual_ranks,
        minimum_assignments=args.min_expert_assignments,
        maximum_validation_error=args.max_validation_error,
        ridge=args.ridge,
        repeats=args.repeats,
    )
    report.update({
        "experiment": "TinyMoE layer-adaptive w2 representation selector",
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "layer": args.layer,
        "projection": "w2",
        "expert_ids": [item["expert"] for item in selected_experts],
        "expert_bank_shape": list(bank.shape),
        "trace_path": str(Path(args.trace).resolve()),
        "calibration_prompt_range": list(ranges["calibration"]),
        "validation_prompt_range": list(ranges["validation"]),
        "final_test_prompt_range": list(ranges["final_test"]),
        "calibration_assignment_count": int(splits["calibration"]["inputs"].shape[0]),
        "validation_assignment_count": int(splits["validation"]["inputs"].shape[0]),
        "final_test_assignment_count": int(splits["final_test"]["inputs"].shape[0]),
        "base_ranks": args.base_ranks,
        "residual_ranks": args.residual_ranks,
        "minimum_expert_assignments": args.min_expert_assignments,
        "selection_used_final_test": False,
    })
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--trace", required=True)
    parser.add_argument("--layer", required=True, type=int)
    parser.add_argument("--max-experts", type=int, default=8)
    parser.add_argument("--base-ranks", type=int, nargs="+", default=[2, 4, 6, 7])
    parser.add_argument("--residual-ranks", type=int, nargs="+", default=[8, 16, 32, 64])
    parser.add_argument("--calibration-min", type=int, default=0)
    parser.add_argument("--calibration-max", type=int, default=32)
    parser.add_argument("--validation-min", type=int, default=32)
    parser.add_argument("--validation-max", type=int, default=48)
    parser.add_argument("--test-min", type=int, default=48)
    parser.add_argument("--test-max", type=int, default=64)
    parser.add_argument("--min-expert-assignments", type=int, default=4)
    parser.add_argument("--max-validation-error", type=float, default=0.05)
    parser.add_argument("--ridge", type=float, default=1e-4)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--output", default="adaptive_w2_selector_report.json")
    args = parser.parse_args()
    if args.layer < 0 or args.max_experts < 2:
        parser.error("layer must be nonnegative and max-experts at least 2")
    if not args.base_ranks or any(
        rank < 1 or rank >= args.max_experts for rank in args.base_ranks
    ):
        parser.error("base ranks must be in [1,max-experts-1]")
    if not args.residual_ranks or any(rank < 1 for rank in args.residual_ranks):
        parser.error("residual ranks must be positive")
    if args.max_validation_error < 0:
        parser.error("max-validation-error must be nonnegative")
    if args.min_expert_assignments < 1 or args.repeats < 1 or args.threads < 1:
        parser.error("minimum assignments, repeats and threads must be positive")
    if not (
        args.calibration_max <= args.validation_min
        or args.validation_max <= args.calibration_min
    ) or not (
        args.validation_max <= args.test_min
        or args.test_max <= args.validation_min
    ) or not (
        args.calibration_max <= args.test_min
        or args.test_max <= args.calibration_min
    ):
        parser.error("calibration, validation and final-test ranges must be disjoint")
    Path(args.output).write_text(
        json.dumps(run(args), indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()

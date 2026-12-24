"""Activation-conditioned low-rank residual correction for real TinyMoE experts.

The base is expert-axis decomposition (EAD). For each expert, fit a compact
input-to-output correction from calibration activations, then evaluate on
held-out prompts. Calibration and evaluation are split by prompt ID.

This is an offline research prototype, not a fused kernel or task-quality test.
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

from analyze_real_moe_checkpoint import discover_expert_keys
from analyze_real_moe_expert_axis import (
    dense_routed_forward,
    factor_expert_axis,
    expert_axis_routed_forward,
    relative_error,
)


def fit_activation_residual(x: torch.Tensor, residual_y: torch.Tensor, rank: int, ridge: float = 1e-4, sample_weights: torch.Tensor | None = None):
    """Fit a rank-q output-subspace correction: x @ B @ U.T."""
    if x.ndim != 2 or residual_y.ndim != 2 or x.shape[0] != residual_y.shape[0]:
        raise ValueError("x and residual_y must be 2D with matching sample counts")
    if rank < 1 or ridge < 0:
        raise ValueError("rank must be positive and ridge non-negative")
    if x.shape[0] == 0:
        return None, None
    y = residual_y.float()
    x = x.float()
    if sample_weights is None:
        weights = torch.ones(x.shape[0], dtype=x.dtype, device=x.device)
    else:
        weights = sample_weights.float().clamp_min(0)
        if weights.shape != (x.shape[0],) or not bool(torch.any(weights > 0)):
            raise ValueError("sample_weights must be non-negative, match samples and contain a positive value")
    sqrt_weights = weights.sqrt().unsqueeze(1)
    _, _, vh = torch.linalg.svd(y * sqrt_weights, full_matrices=False)
    q = min(rank, vh.shape[0], vh.shape[1])
    output_basis = vh[:q].T.contiguous()
    target_coeff = y @ output_basis
    weighted_x = x * sqrt_weights
    weighted_coeff = target_coeff * sqrt_weights
    gram = weighted_x.T @ weighted_x
    scale = torch.trace(gram) / max(gram.shape[0], 1)
    regularized = gram + torch.eye(gram.shape[0], device=x.device) * (ridge * scale.clamp_min(1e-12))
    mapping = torch.linalg.solve(regularized, weighted_x.T @ weighted_coeff)
    return mapping.to(torch.float16), output_basis.T.to(torch.float16)


def apply_activation_residual(x: torch.Tensor, mapping16: torch.Tensor, output_basis16: torch.Tensor):
    """Apply the stored low-rank correction to a batch of input activations."""
    if mapping16 is None or output_basis16 is None:
        return x.new_zeros((x.shape[0], 0))
    return (x.float() @ mapping16.float()) @ output_basis16.float()


def corrected_routed_forward(x, indices, route, mean16, coeff16, basis16, corrections, out_features, in_features):
    base = expert_axis_routed_forward(x, indices, route, mean16, coeff16, basis16, out_features, in_features)
    residual = x.new_zeros(base.shape)
    for expert_id, correction in enumerate(corrections):
        mapping, output_basis = correction
        if mapping is None:
            continue
        token_ids, slots = torch.where(indices == expert_id)
        if token_ids.numel() == 0:
            continue
        delta = apply_activation_residual(x[token_ids], mapping, output_basis)
        residual.index_add_(0, token_ids, delta * route[token_ids, slots].unsqueeze(-1))
    return base + residual


def _load_trace(path, prompt_min, prompt_max, limit):
    trace = np.load(path)
    prompt_ids = np.asarray(trace["prompt_ids"], dtype=np.int64)
    mask = prompt_ids >= prompt_min
    if prompt_max is not None:
        mask &= prompt_ids < prompt_max
    selected = np.flatnonzero(mask)[:limit]
    return (
        torch.from_numpy(np.asarray(trace["activations"][selected], dtype=np.float32)),
        torch.from_numpy(np.asarray(trace["expert_indices"][selected], dtype=np.int64)),
        torch.from_numpy(np.asarray(trace["routing_weights"][selected], dtype=np.float32)),
        prompt_ids[selected],
    )


def run(args):
    entries = discover_expert_keys(args.checkpoint)
    selected = sorted(
        [e for e in entries if e["layer"] == args.layer and e["projection"] == args.projection],
        key=lambda e: e["expert"],
    )[:args.max_experts]
    if len(selected) != args.max_experts:
        raise RuntimeError(f"expected {args.max_experts} experts, found {len(selected)}")
    with safe_open(args.checkpoint, framework="np") as handle:
        arrays = [np.asarray(handle.get_tensor(item["key"]), dtype=np.float32) for item in selected]
    if len({a.shape for a in arrays}) != 1:
        raise ValueError("expert projection shapes differ")
    bank = torch.from_numpy(np.stack(arrays))
    experts, out_features, in_features = bank.shape

    x_train, idx_train, route_train, train_prompt_ids = _load_trace(
        args.trace, args.train_prompt_min, args.train_prompt_max, args.max_tokens
    )
    x_test, idx_test, route_test, test_prompt_ids = _load_trace(
        args.trace, args.test_prompt_min, args.test_prompt_max, args.max_tokens
    )
    for name, x, idx, route in (("train", x_train, idx_train, route_train), ("test", x_test, idx_test, route_test)):
        if x.shape[0] == 0 or x.shape[1] != in_features or idx.shape != (x.shape[0], args.top_k) or route.shape != idx.shape:
            raise ValueError(f"{name} trace split is empty or incompatible with checkpoint/top-k")

    dense_test = dense_routed_forward(x_test, idx_test, route_test, bank)
    dense_train = dense_routed_forward(x_train, idx_train, route_train, bank)
    reconstructed, mean16, coeff16, basis16 = factor_expert_axis(bank, args.base_rank)
    base_train = dense_routed_forward(x_train, idx_train, route_train, reconstructed)
    base_test = expert_axis_routed_forward(x_test, idx_test, route_test, mean16, coeff16, basis16, out_features, in_features)
    cases = []
    train_counts = []
    for expert_id in range(experts):
        token_ids, slots = torch.where(idx_train == expert_id)
        train_counts.append({"assignments": int(token_ids.numel()), "router_weight_sum": float(route_train[token_ids, slots].sum().item())})

    base_storage = mean16.numel() * 2 + coeff16.numel() * 2 + basis16.numel() * 2
    dense_storage = bank.numel() * 2
    for rank in args.residual_ranks:
        corrections = []
        per_expert = []
        for expert_id in range(experts):
            token_ids, slots = torch.where(idx_train == expert_id)
            if token_ids.numel() == 0:
                corrections.append((None, None))
                per_expert.append({"expert": expert_id, "train_assignments": 0, "effective_rank": 0})
                continue
            xe = x_train[token_ids]
            exact = xe @ bank[expert_id].T
            base = xe @ reconstructed[expert_id].T
            mapping, output_basis = fit_activation_residual(
                xe, exact - base, rank, args.ridge, route_train[token_ids, slots]
            )
            corrections.append((mapping, output_basis))
            per_expert.append({
                "expert": expert_id,
                "train_assignments": int(token_ids.numel()),
                "effective_rank": int(mapping.shape[1]),
            })

        residual_storage = sum(
            (0 if m is None else (m.numel() + u.numel()) * 2)
            for m, u in corrections
        )
        train_pred = corrected_routed_forward(
            x_train, idx_train, route_train, mean16, coeff16, basis16,
            corrections, out_features, in_features
        )
        test_pred = corrected_routed_forward(
            x_test, idx_test, route_test, mean16, coeff16, basis16,
            corrections, out_features, in_features
        )
        dense_times, base_times, corrected_times = [], [], []
        # One warm-up pass per path before collecting comparable medians.
        dense_routed_forward(x_test, idx_test, route_test, bank)
        expert_axis_routed_forward(x_test, idx_test, route_test, mean16, coeff16, basis16, out_features, in_features)
        corrected_routed_forward(x_test, idx_test, route_test, mean16, coeff16, basis16,
                                 corrections, out_features, in_features)
        for _ in range(args.repeats):
            t = time.perf_counter()
            dense_routed_forward(x_test, idx_test, route_test, bank)
            dense_times.append((time.perf_counter() - t) * 1000)
            t = time.perf_counter()
            expert_axis_routed_forward(x_test, idx_test, route_test, mean16, coeff16, basis16, out_features, in_features)
            base_times.append((time.perf_counter() - t) * 1000)
            t = time.perf_counter()
            corrected_routed_forward(x_test, idx_test, route_test, mean16, coeff16, basis16,
                                     corrections, out_features, in_features)
            corrected_times.append((time.perf_counter() - t) * 1000)
        cases.append({
            "residual_rank": rank,
            "base_rank": args.base_rank,
            "train_output_relative_error": relative_error(dense_train, train_pred),
            "heldout_output_relative_error": relative_error(dense_test, test_pred),
            "base_only_heldout_output_relative_error": relative_error(dense_test, base_test),
            "residual_storage_bytes_fp16": residual_storage,
            "total_storage_bytes_fp16": base_storage + residual_storage,
            "dense_fp16_storage_bytes": dense_storage,
            "storage_ratio_vs_dense_fp16": dense_storage / max(base_storage + residual_storage, 1),
            "dense_median_ms": statistics.median(dense_times),
            "base_only_median_ms": statistics.median(base_times),
            "corrected_median_ms": statistics.median(corrected_times),
            "corrected_speedup_vs_dense": statistics.median(dense_times) / max(statistics.median(corrected_times), 1e-12),
            "per_expert_calibration": per_expert,
        })
    return {
        "experiment": "Activation-conditioned low-rank residual correction",
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "layer": args.layer,
        "projection": args.projection,
        "expert_ids": [e["expert"] for e in selected],
        "expert_bank_shape": list(bank.shape),
        "base_method": "Expert-axis decomposition with FP16 factors",
        "base_rank": args.base_rank,
        "train_prompt_range_exclusive": [args.train_prompt_min, args.train_prompt_max],
        "heldout_prompt_range_exclusive": [args.test_prompt_min, args.test_prompt_max],
        "train_tokens": int(x_train.shape[0]),
        "heldout_tokens": int(x_test.shape[0]),
        "train_prompt_token_counts": np.bincount(train_prompt_ids, minlength=args.train_prompt_max or (int(train_prompt_ids.max()) + 1)).tolist(),
        "heldout_prompt_token_counts": np.bincount(test_prompt_ids, minlength=args.test_prompt_max or (int(test_prompt_ids.max()) + 1)).tolist(),
        "train_expert_assignments": train_counts,
        "base_only_train_output_relative_error": relative_error(dense_train, base_train),
        "base_only_heldout_output_relative_error": relative_error(dense_test, base_test),
        "base_storage_bytes_fp16": base_storage,
        "dense_fp16_storage_bytes": dense_storage,
        "residual_rank_cases": cases,
        "warning": "Small fixed-prompt calibration/evaluation experiment; no generation-quality claim or fused-kernel performance claim.",
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--trace", required=True)
    p.add_argument("--layer", type=int, default=0)
    p.add_argument("--projection", choices=["w1", "w2", "w3"], default="w1")
    p.add_argument("--max-experts", type=int, default=8)
    p.add_argument("--top-k", type=int, default=2)
    p.add_argument("--base-rank", type=int, default=2)
    p.add_argument("--residual-ranks", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    p.add_argument("--train-prompt-min", type=int, default=0)
    p.add_argument("--train-prompt-max", type=int, default=8)
    p.add_argument("--test-prompt-min", type=int, default=8)
    p.add_argument("--test-prompt-max", type=int, default=12)
    p.add_argument("--max-tokens", type=int, default=512)
    p.add_argument("--ridge", type=float, default=1e-4)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--output", default="real_tinymoe_activation_residual.json")
    a = p.parse_args()
    if a.max_experts < 2 or not 1 <= a.top_k <= a.max_experts or a.base_rank < 1 or a.base_rank >= a.max_experts:
        p.error("invalid expert, top-k or base rank")
    if a.train_prompt_min < 0 or a.train_prompt_max <= a.train_prompt_min or a.test_prompt_min < 0 or a.test_prompt_max <= a.test_prompt_min:
        p.error("invalid prompt split")
    if a.train_prompt_min < a.test_prompt_max and a.test_prompt_min < a.train_prompt_max:
        p.error("training and held-out prompt ranges must not overlap")
    if any(r < 1 for r in a.residual_ranks) or a.max_tokens < 1 or a.repeats < 1 or a.threads < 1:
        p.error("invalid residual rank, token, repeat or thread count")
    torch.set_num_threads(a.threads)
    result = run(a)
    rendered = json.dumps(result, indent=2)
    print(rendered)
    Path(a.output).write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

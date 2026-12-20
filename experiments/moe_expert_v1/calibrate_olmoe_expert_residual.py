"""Build a calibration-aware sparse residual plan from real OLMoE tensors.

Requires a local calibration bundle captured at the input to the selected
expert projection. This script intentionally analyses one projection at a
time to bound CPU memory use.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from analyze_olmoe_expert_bank import load_expert_bank, PROJECTIONS
from matrixflow_moe_lattice import decompose_expert_bank
from matrixflow_moe_sparse_residual import build_calibrated_sparse_residual_plan


def load_calibration_bundle(path: Path, experts: int, input_width: int):
    """Load tensor or dict {'activations': tensor, 'sample_weights': optional}."""
    try:
        raw = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:  # Older supported PyTorch fallback.
        raw = torch.load(path, map_location="cpu")

    if isinstance(raw, torch.Tensor):
        activations, sample_weights = raw, None
    elif isinstance(raw, dict):
        key = next((k for k in ("activations", "input_activations", "x") if k in raw), None)
        if key is None:
            raise ValueError("calibration bundle needs an activations tensor")
        activations = raw[key]
        sample_weights = raw.get("sample_weights")
    else:
        raise ValueError("calibration bundle must be a tensor or tensor dictionary")

    activations = torch.as_tensor(activations, dtype=torch.float32, device="cpu")
    if activations.ndim == 2:
        if activations.shape[1] != input_width:
            raise ValueError(f"shared activations must have input width {input_width}")
    elif activations.ndim == 3:
        if activations.shape[0] != experts or activations.shape[2] != input_width:
            raise ValueError(
                f"expert activations must have shape [experts={experts}, samples, in={input_width}]"
            )
    else:
        raise ValueError("activations must be [samples,in] or [experts,samples,in]")
    if activations.shape[-2] == 0:
        raise ValueError("calibration bundle contains no activation samples")
    if not torch.isfinite(activations).all():
        raise ValueError("calibration activations must be finite")
    if sample_weights is not None:
        sample_weights = torch.as_tensor(sample_weights, dtype=torch.float32, device="cpu")
        n = activations.shape[-2]
        expected = (n,) if sample_weights.ndim == 1 else (experts, n)
        if tuple(sample_weights.shape) != expected:
            raise ValueError(f"sample_weights must have shape {expected}")
        if not torch.isfinite(sample_weights).all() or torch.any(sample_weights < 0):
            raise ValueError("sample_weights must be finite and non-negative")
        if sample_weights.ndim == 1:
            if sample_weights.sum() <= 0:
                raise ValueError("sample_weights must have positive sum")
        elif torch.any(sample_weights.sum(dim=1) <= 0):
            raise ValueError("each expert needs positive sample weight")
    return activations.contiguous(), sample_weights


def serializable_plan(plan):
    """Convert the plan dataclasses into a plain tensor/dict checkpoint."""
    lattice = plan.base_lattice
    base = {
        "mode": lattice.mode,
        "row_bases": lattice.row_bases,
        "col_bases": lattice.col_bases,
        "cores": lattice.cores,
        "shape": lattice.shape,
        "tile_shape": lattice.tile_shape,
        "ranks": lattice.ranks,
        "base_relative_error": lattice.base_relative_error,
        "selected_relative_error": lattice.selected_relative_error,
        "int4_baseline_relative_error": lattice.int4_baseline_relative_error,
        "base_storage_bytes": lattice.base_storage_bytes,
    }
    residual = None
    if plan.residual is not None:
        residual = {
            "coordinates": plan.residual.coordinates,
            "packed": plan.residual.packed,
            "scales": plan.residual.scales,
            "shape": plan.residual.shape,
            "tile_shape": plan.residual.tile_shape,
            "total_blocks": plan.residual.total_blocks,
        }
    fallback = None
    if plan.fallback_weights is not None:
        q = plan.fallback_weights
        fallback = {
            "packed": q.packed,
            "scales": q.scales,
            "shape": q.shape,
            "group_size": q.group_size,
            "original_dtype": str(q.original_dtype),
        }
    return {
        "format": "matrixflow_calibrated_sparse_residual_v1",
        "mode": plan.mode,
        "selection_metric": plan.selection_metric,
        "base_lattice": base,
        "residual": residual,
        "fallback_weights": fallback,
        "metrics": {
            "base_relative_error": plan.base_relative_error,
            "selected_relative_error": plan.selected_relative_error,
            "int4_baseline_relative_error": plan.int4_baseline_relative_error,
            "calibration_relative_output_error": plan.calibration_relative_output_error,
            "int4_calibration_relative_output_error": plan.int4_calibration_relative_output_error,
            "selected_score_fraction": plan.selected_score_fraction,
            "storage_nbytes": plan.storage_nbytes,
        },
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights-dir", type=Path, default=None)
    p.add_argument("--hf-repo", default="allenai/OLMoE-1B-7B-0125-Instruct")
    p.add_argument("--revision", default="main")
    p.add_argument("--layer", type=int, default=0)
    p.add_argument("--projection", choices=PROJECTIONS, default="gate_proj")
    p.add_argument("--experts", type=int, default=64)
    p.add_argument("--calibration-file", type=Path, required=True)
    p.add_argument("--selection-metric", choices=("energy", "activation", "quantization"), default="quantization")
    p.add_argument("--tile-out", type=int, default=64)
    p.add_argument("--tile-in", type=int, default=128)
    p.add_argument("--rank-out", type=int, default=8)
    p.add_argument("--rank-in", type=int, default=8)
    p.add_argument("--group-size", type=int, default=128)
    p.add_argument("--passes", type=int, default=2)
    p.add_argument("--max-weight-error", type=float, default=0.10)
    p.add_argument("--max-output-error", type=float, default=0.05)
    p.add_argument("--min-improvement-vs-int4", type=float, default=0.05)
    p.add_argument("--max-storage-fraction-fp16", type=float, default=0.75)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--output", type=Path, default=None)
    p.add_argument("--save-plan", type=Path, default=None)
    args = p.parse_args()

    if args.layer < 0 or args.experts < 1 or args.threads < 1:
        p.error("layer must be non-negative; experts and threads must be positive")
    if args.tile_in % 2 or args.tile_in % args.group_size:
        p.error("--tile-in and --group-size must be positive even divisors of input width")
    if args.group_size <= 0 or args.group_size % 2:
        p.error("--group-size must be a positive even integer")
    torch.set_num_threads(args.threads)

    load_start = time.perf_counter()
    weights, load_details = load_expert_bank(
        args.layer, args.projection, args.weights_dir,
        args.hf_repo, args.revision, args.experts,
    )
    load_ms = (time.perf_counter() - load_start) * 1000.0
    experts, out_features, in_features = weights.shape
    if out_features % args.tile_out or in_features % args.tile_in or in_features % args.group_size:
        p.error("projection dimensions must divide evenly by tile and group sizes")

    activations, sample_weights = load_calibration_bundle(
        args.calibration_file, experts, in_features
    )

    build_start = time.perf_counter()
    lattice = decompose_expert_bank(
        weights,
        tile_out=args.tile_out,
        tile_in=args.tile_in,
        rank_out=args.rank_out,
        rank_in=args.rank_in,
        alternating_passes=args.passes,
        residual_group_size=args.group_size,
        retain_lattice_base_for_calibration=True,
    )
    lattice_ms = (time.perf_counter() - build_start) * 1000.0

    plan_start = time.perf_counter()
    plan = build_calibrated_sparse_residual_plan(
        weights,
        lattice,
        activations,
        selection_metric=args.selection_metric,
        sample_weights=sample_weights,
        max_relative_error=args.max_weight_error,
        max_calibration_output_error=args.max_output_error,
        min_calibration_improvement_vs_int4=args.min_improvement_vs_int4,
        max_storage_fraction_of_fp16=args.max_storage_fraction_fp16,
    )
    plan_ms = (time.perf_counter() - plan_start) * 1000.0

    dense_fp16_bytes = weights.numel() * 2
    report = {
        "mode": "real_olmoe_calibration_aware_expert_residual_plan",
        "model_repo": args.hf_repo or str(args.weights_dir),
        "revision": args.revision,
        "layer": args.layer,
        "projection": args.projection,
        "experts_loaded": experts,
        "weight_shape_expert_out_in": list(weights.shape),
        "calibration_shape": list(activations.shape),
        "calibration_file": str(args.calibration_file),
        "selection_metric": args.selection_metric,
        "load_details": load_details,
        "load_time_ms": load_ms,
        "lattice_build_time_ms": lattice_ms,
        "calibrated_plan_time_ms": plan_ms,
        "plan_mode": plan.mode,
        "base_relative_error": plan.base_relative_error,
        "selected_relative_weight_error": plan.selected_relative_error,
        "calibration_relative_output_error": plan.calibration_relative_output_error,
        "full_int4_calibration_relative_output_error": plan.int4_calibration_relative_output_error,
        "storage_nbytes": plan.storage_nbytes,
        "dense_fp16_bytes": dense_fp16_bytes,
        "storage_fraction_of_fp16": plan.storage_nbytes / max(1, dense_fp16_bytes),
        "selected_score_fraction": plan.selected_score_fraction,
        "residual_active_fraction": plan.residual.active_fraction if plan.residual is not None else 0.0,
        "notes": [
            "One layer and one projection are prepared per invocation.",
            "Calibration activations must be captured at the exact input to this projection.",
            "The result is only as representative as the supplied prompt, sequence and routing calibration distribution.",
            "This is offline CPU model preparation; it is not an inference speed benchmark.",
        ],
    }
    rendered = json.dumps(report, indent=2, default=str)
    print(rendered)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    if args.save_plan:
        args.save_plan.parent.mkdir(parents=True, exist_ok=True)
        torch.save(serializable_plan(plan), args.save_plan)
        print(f"Plan tensors written to: {args.save_plan}")


if __name__ == "__main__":
    main()

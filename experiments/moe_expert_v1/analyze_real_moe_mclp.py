"""Analyse real Mixtral-style expert matrices with the 4D MCLP lattice on CPU.

This reads selected Safetensors expert projections, fits the existing
shared-basis 4D lattice, and compares its output with dense FP32 on Gaussian
probe activations. It is a weight-structure study, not model-quality validation.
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
from matrixflow_tensor_lattice import (
    lattice_storage_report,
    tensor_lattice_decompose,
    tensor_lattice_linear,
)


def run(args):
    entries = discover_expert_keys(args.checkpoint)
    selected = sorted(
        [e for e in entries
         if e["layer"] == args.layer and e["projection"] == args.projection],
        key=lambda e: e["expert"],
    )[:args.max_experts]
    if not selected:
        raise RuntimeError(
            f"No matching expert tensors for layer={args.layer}, "
            f"projection={args.projection}"
        )

    rng = np.random.default_rng(args.seed)
    results = []
    with safe_open(args.checkpoint, framework="np") as handle:
        for item in selected:
            weight = np.asarray(handle.get_tensor(item["key"]), dtype=np.float32)
            if weight.shape[0] % args.tile_out or weight.shape[1] % args.tile_in:
                raise ValueError(f"Tile shape does not divide weight shape {weight.shape}")
            weight_t = torch.from_numpy(weight.copy())

            fit_start = time.perf_counter()
            lattice = tensor_lattice_decompose(
                weight_t,
                tile_rows=args.tile_out,
                tile_cols=args.tile_in,
                rank_out=args.rank_out,
                rank_in=args.rank_in,
                alternating_passes=args.passes,
                residual_group_size=args.group_size,
                base_only_tolerance=args.base_tolerance,
                max_storage_fraction_of_fp16=args.max_fp16_fraction,
            )
            fit_ms = (time.perf_counter() - fit_start) * 1000.0

            x = rng.normal(size=(args.batch, weight.shape[1])).astype(np.float32)
            dense_y = x @ weight.T
            lattice_y = tensor_lattice_linear(torch.from_numpy(x), lattice).numpy()
            output_error = float(
                np.linalg.norm(lattice_y - dense_y) /
                (np.linalg.norm(dense_y) + 1e-30)
            )

            dense_times = []
            lattice_times = []
            for _ in range(args.repeats):
                start = time.perf_counter()
                x @ weight.T
                dense_times.append((time.perf_counter() - start) * 1000.0)
                start = time.perf_counter()
                tensor_lattice_linear(torch.from_numpy(x), lattice)
                lattice_times.append((time.perf_counter() - start) * 1000.0)

            results.append({
                **item,
                "weight_shape": list(weight.shape),
                "tile_shape": [args.tile_out, args.tile_in],
                "ranks": [args.rank_out, args.rank_in],
                "fit_time_ms": fit_ms,
                "lattice_mode": lattice.mode,
                "storage": lattice_storage_report(lattice, weight_t),
                "base_relative_error": lattice.base_relative_error,
                "selected_weight_relative_error": lattice.selected_relative_error,
                "random_activation_projection_relative_error": output_error,
                "dense_median_ms": statistics.median(dense_times),
                "lattice_median_ms": statistics.median(lattice_times),
            })

    return {
        "experiment": "Real TinyMoE expert 4D MCLP CPU analysis",
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "layer": args.layer,
        "projection": args.projection,
        "selected_experts": len(results),
        "device": "CPU",
        "activation_source": "seeded Gaussian probes; not model-captured activations",
        "configuration": {
            "tile_out": args.tile_out,
            "tile_in": args.tile_in,
            "rank_out": args.rank_out,
            "rank_in": args.rank_in,
            "alternating_passes": args.passes,
            "residual_group_size": args.group_size,
            "base_tolerance": args.base_tolerance,
            "max_fp16_storage_fraction": args.max_fp16_fraction,
            "batch": args.batch,
            "repeats": args.repeats,
        },
        "results": results,
        "warning": (
            "Real pretrained weights are analysed, but activations are Gaussian "
            "probes. This is not task-quality validation. The Python/PyTorch "
            "reference is not a fused CPU or CUDA kernel."
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--projection", choices=["w1", "w2", "w3"], default="w1")
    parser.add_argument("--max-experts", type=int, default=2)
    parser.add_argument("--tile-out", type=int, default=64)
    parser.add_argument("--tile-in", type=int, default=128)
    parser.add_argument("--rank-out", type=int, default=8)
    parser.add_argument("--rank-in", type=int, default=8)
    parser.add_argument("--passes", type=int, default=2)
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--base-tolerance", type=float, default=0.01)
    parser.add_argument("--max-fp16-fraction", type=float, default=0.75)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--seed", type=int, default=20261224)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--output", default="real_tinymoe_mclp_report.json")
    args = parser.parse_args()
    if args.max_experts < 1 or args.threads < 1:
        parser.error("--max-experts and --threads must be positive")
    torch.set_num_threads(args.threads)
    report = run(args)
    rendered = json.dumps(report, indent=2)
    print(rendered)
    Path(args.output).write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

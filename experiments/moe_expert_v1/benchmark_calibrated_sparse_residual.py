"""Compare energy, activation-aware and quantization-aware residual tile plans.

The synthetic calibration fixture deliberately activates only one input cell
while assigning larger coefficient energy to inactive cells. It isolates the
reason calibration-aware ranking can outperform raw weight magnitude. This is
a mechanism test, not a pretrained model result.
"""
from __future__ import annotations

import argparse
import json
import torch

from matrixflow_moe_lattice import MultiExpertLatticeWeights
from matrixflow_int4 import pack_signed_int4
from matrixflow_moe_sparse_residual import build_calibrated_sparse_residual_plan


def make_fixture(experts: int, samples: int, seed: int):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    out_features = in_features = 64
    tile_out = tile_in = 16
    n_rows = n_cols = 4
    weights = torch.zeros(experts, out_features, in_features)
    cell_amplitude = (0.25, 1.0, 0.75, 0.5)
    for e in range(experts):
        for row in range(n_rows):
            for col in range(n_cols):
                block = torch.randn(tile_out, tile_in, generator=gen)
                weights[
                    e,
                    row * tile_out:(row + 1) * tile_out,
                    col * tile_in:(col + 1) * tile_in,
                ] = block * cell_amplitude[col]

    calibration = torch.zeros(experts, samples, in_features)
    calibration[:, :, :tile_in] = torch.randn(experts, samples, tile_in, generator=gen)
    lattice = MultiExpertLatticeWeights(
        mode="shared_expert_lattice_base_only",
        row_bases=[torch.zeros(tile_out, 1) for _ in range(n_rows)],
        col_bases=[torch.zeros(1, tile_in) for _ in range(n_cols)],
        cores=torch.zeros(experts, n_rows, n_cols, 1, 1, dtype=torch.float16),
        residual=None,
        shape=(experts, out_features, in_features),
        tile_shape=(tile_out, tile_in),
        ranks=(1, 1),
        base_relative_error=1.0,
        selected_relative_error=1.0,
        int4_baseline_relative_error=1.0,
        base_storage_bytes=0,
        residual_storage_bytes=0,
    )
    return weights, lattice, calibration


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experts", type=int, default=4)
    parser.add_argument("--samples", type=int, default=64)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--output", default="")
    args = parser.parse_args()
    if args.experts < 1 or args.samples < 1:
        parser.error("--experts and --samples must be positive")

    weights, lattice, calibration = make_fixture(args.experts, args.samples, args.seed)
    int4_baseline = pack_signed_int4(
        weights.reshape(args.experts * 64, 64), group_size=16
    )
    reports = []
    for metric in ("energy", "activation", "quantization"):
        plan = build_calibrated_sparse_residual_plan(
            weights,
            lattice,
            calibration,
            selection_metric=metric,
            max_relative_error=0.995,
            max_calibration_output_error=0.20,
            min_calibration_improvement_vs_int4=0.0,
            max_storage_fraction_of_fp16=1.0,
            keep_fractions=(0.25, 0.375, 0.5, 0.75, 1.0),
        )
        reports.append({
            "selector": metric,
            "mode": plan.mode,
            "selected_relative_weight_error": plan.selected_relative_error,
            "calibration_relative_output_error": plan.calibration_relative_output_error,
            "int4_calibration_relative_output_error": plan.int4_calibration_relative_output_error,
            "storage_bytes": plan.storage_nbytes,
            "dense_fp16_bytes": weights.numel() * 2,
            "full_int4_baseline_bytes": int4_baseline.storage_nbytes,
            "storage_fraction_of_fp16": plan.storage_nbytes / (weights.numel() * 2),
            "storage_fraction_of_full_int4": plan.storage_nbytes / int4_baseline.storage_nbytes,
            "selected_residual_block_fraction": (
                plan.residual.active_fraction if plan.residual is not None else 0.0
            ),
            "selected_score_fraction": plan.selected_score_fraction,
        })

    report = {
        "shape_expert_out_in": list(weights.shape),
        "tile_out_in": [16, 16],
        "calibration_samples_per_expert": args.samples,
        "active_calibration_input_cells": [0],
        "selectors": reports,
        "interpretation": (
            "Controlled synthetic residual-selection mechanism test. "
            "The base lattice is zero to isolate selector behaviour; "
            "not a pretrained OLMoE quality or speed result."
        ),
    }
    rendered = json.dumps(report, indent=2)
    print(rendered)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as handle:
            handle.write(rendered + "\n")


if __name__ == "__main__":
    main()

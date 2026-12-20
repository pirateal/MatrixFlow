"""CPU benchmark for the 5D cross-expert MatrixFlow lattice.

Creates a structured shared-basis expert bank and an unrelated random control.
The benchmark reports adaptive representation choice, selected top-k output
error, storage, CPU reference timing and theoretical contraction MAC counts.
Synthetic banks validate the mechanism only, not a pretrained MoE model.
"""
from __future__ import annotations
import argparse
import json
import statistics
import time
from pathlib import Path
import torch

from matrixflow_moe_lattice import (
    decompose_expert_bank,
    multi_expert_lattice_forward,
    multi_expert_storage_report,
)


def make_bank(experts, out_features, in_features, tile_out, tile_in,
              rank, noise, seed):
    n_rows, n_cols = out_features // tile_out, in_features // tile_in
    generator = torch.Generator().manual_seed(seed)
    row_bases = [
        torch.linalg.qr(torch.randn(tile_out, rank, generator=generator)).Q
        for _ in range(n_rows)
    ]
    col_bases = [
        torch.linalg.qr(torch.randn(tile_in, rank, generator=generator)).Q.T
        for _ in range(n_cols)
    ]
    weights = torch.empty(experts, out_features, in_features)
    for expert in range(experts):
        for row in range(n_rows):
            for col in range(n_cols):
                core = torch.randn(rank, rank, generator=generator) * 0.1
                weights[
                    expert, row*tile_out:(row+1)*tile_out,
                    col*tile_in:(col+1)*tile_in,
                ] = row_bases[row] @ core @ col_bases[col]
    if noise:
        weights += noise * torch.randn(weights.shape, generator=generator)
    return weights


def rel_error(reference, candidate):
    return float((torch.linalg.vector_norm(reference - candidate) /
                  torch.linalg.vector_norm(reference).clamp_min(1e-12)).item())


def median_ms(fn, warmup, iterations):
    for _ in range(warmup):
        fn()
    samples = []
    for _ in range(iterations):
        start = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - start) * 1000.0)
    return statistics.median(samples)


def operation_model(experts, out_features, in_features, tile_out, tile_in,
                    rank_out, rank_in, top_k):
    row_cells = out_features // tile_out
    col_cells = in_features // tile_in
    shared_input = col_cells * rank_in * tile_in
    per_expert_cores = row_cells * col_cells * rank_out * rank_in
    per_expert_output = row_cells * tile_out * rank_out
    per_expert_base = per_expert_cores + per_expert_output
    dense_per_expert = out_features * in_features
    return {
        "shared_input_projector_macs_per_token": shared_input,
        "per_selected_expert_core_macs": per_expert_cores,
        "per_selected_expert_output_basis_macs": per_expert_output,
        "per_selected_expert_base_macs": per_expert_base,
        "dense_per_expert_projection_macs": dense_per_expert,
        "dense_topk_projection_macs": top_k * dense_per_expert,
        "lattice_topk_base_macs_including_shared_input": shared_input + top_k * per_expert_base,
        "base_only_theoretical_mac_reduction_vs_dense_topk": (
            top_k * dense_per_expert / max(1, shared_input + top_k * per_expert_base)
        ),
        "warning": "Hybrid INT4 residuals add a further near-dense correction projection; the base-only MAC estimate does not include that residual cost.",
    }


def benchmark_case(name, weights, args, expert_ids):
    start = time.perf_counter()
    lattice = decompose_expert_bank(
        weights,
        tile_out=args.tile_out,
        tile_in=args.tile_in,
        rank_out=args.rank,
        rank_in=args.rank,
        alternating_passes=args.passes,
        residual_group_size=args.group_size,
    )
    build_ms = (time.perf_counter() - start) * 1000.0

    generator = torch.Generator().manual_seed(args.seed + 700)
    inputs = torch.randn(args.batch, weights.shape[-1], generator=generator)
    reference_experts = torch.stack([
        inputs @ weights[index].T for index in expert_ids
    ], dim=1)
    candidate = multi_expert_lattice_forward(inputs, expert_ids, lattice)
    router = torch.arange(1, len(expert_ids) + 1, dtype=torch.float32)
    router /= router.sum()
    reference_routed = (reference_experts * router.view(1, -1, 1)).sum(dim=1)
    candidate_routed = multi_expert_lattice_forward(
        inputs, expert_ids, lattice, router
    )
    return {
        "case": name,
        "weight_bank_shape_expert_out_in": list(weights.shape),
        "selected_expert_ids": expert_ids,
        "build_time_ms": build_ms,
        "representation": multi_expert_storage_report(lattice),
        "topk_output_relative_l2_error": rel_error(reference_experts, candidate),
        "routed_output_relative_l2_error": rel_error(reference_routed, candidate_routed),
        "cpu_median_latency_ms": {
            "dense_topk_reference": median_ms(
                lambda: torch.stack([inputs @ weights[i].T for i in expert_ids], dim=1),
                args.warmup, args.iterations,
            ),
            "lattice_topk_reference": median_ms(
                lambda: multi_expert_lattice_forward(inputs, expert_ids, lattice),
                args.warmup, args.iterations,
            ),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experts", type=int, default=8)
    parser.add_argument("--out-features", type=int, default=128)
    parser.add_argument("--in-features", type=int, default=256)
    parser.add_argument("--tile-out", type=int, default=32)
    parser.add_argument("--tile-in", type=int, default=64)
    parser.add_argument("--rank", type=int, default=4)
    parser.add_argument("--group-size", type=int, default=64)
    parser.add_argument("--passes", type=int, default=2)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--noise", type=float, default=0.0005)
    parser.add_argument("--seed", type=int, default=77)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    if args.experts < args.top_k or args.top_k < 1:
        parser.error("experts must be >= top-k >= 1")
    if args.in_features % args.group_size:
        parser.error("in_features must divide evenly by group-size")
    if args.out_features % args.tile_out or args.in_features % args.tile_in:
        parser.error("feature dimensions must divide evenly into tile dimensions")
    if args.rank > min(args.tile_out, args.tile_in):
        parser.error("rank must not exceed either tile dimension")
    if args.iterations < 1 or args.warmup < 0 or args.threads < 1:
        parser.error("iterations/threads must be positive and warmup non-negative")
    torch.set_num_threads(args.threads)

    structured = make_bank(
        args.experts, args.out_features, args.in_features,
        args.tile_out, args.tile_in, args.rank, args.noise, args.seed,
    )
    random_weights = torch.randn(
        structured.shape, generator=torch.Generator().manual_seed(args.seed + 1)
    ) * 0.04
    expert_ids = list(range(args.top_k))
    reports = [
        benchmark_case("shared_basis_plus_noise", structured, args, expert_ids),
        benchmark_case("unstructured_gaussian_control", random_weights, args, expert_ids),
    ]
    output = {
        "experiment": "5D cross-expert shared-basis lattice",
        "device": "CPU",
        "torch_version": torch.__version__,
        "torch_threads": torch.get_num_threads(),
        "parameters": vars(args) | {"output": str(args.output) if args.output else None},
        "operation_model": operation_model(
            args.experts, args.out_features, args.in_features,
            args.tile_out, args.tile_in, args.rank, args.rank, args.top_k,
        ),
        "reports": reports,
        "caveats": [
            "Synthetic expert weights are generated from shared bases; this does not establish shared-basis structure in a pretrained MoE checkpoint.",
            "The hybrid path adds an INT4 residual projection which can reduce or eliminate the theoretical compute saving of the base-only lattice.",
            "This Python CPU reference is not a speed benchmark for a future fused GPU kernel.",
            "Real-model activation calibration and quality/perplexity testing remain necessary.",
        ],
    }
    rendered = json.dumps(output, indent=2, default=str)
    print(rendered)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
        print(f"Report written to: {args.output}")


if __name__ == "__main__":
    main()

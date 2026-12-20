"""CPU benchmark for adaptive sparse residual blocks on the 5D expert lattice."""
from __future__ import annotations
import argparse
import json
import statistics
import time
from pathlib import Path
import torch

from matrixflow_moe_lattice import decompose_expert_bank
from matrixflow_moe_sparse_residual import (
    build_sparse_residual_plan,
    multi_expert_sparse_residual_forward,
    sparse_residual_storage_report,
)
from matrixflow_int4 import pack_signed_int4, packed_int4_linear_groupwise


def make_shared_bank(experts, out_features, in_features, tile_out, tile_in,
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
    return float((torch.linalg.vector_norm(reference-candidate) /
                  torch.linalg.vector_norm(reference).clamp_min(1e-12)).item())


def median_ms(fn, warmup, iterations):
    for _ in range(warmup):
        fn()
    samples = []
    for _ in range(iterations):
        start = time.perf_counter()
        fn()
        samples.append((time.perf_counter()-start)*1000)
    return statistics.median(samples)


def benchmark_case(name, weights, args):
    start = time.perf_counter()
    lattice = decompose_expert_bank(
        weights, args.tile_out, args.tile_in, args.rank, args.rank,
        args.passes, args.group_size,
    )
    decompose_ms = (time.perf_counter()-start)*1000

    start = time.perf_counter()
    sparse_plan = build_sparse_residual_plan(
        weights, lattice,
        max_relative_error=args.max_relative_error,
        min_improvement=args.min_improvement,
        max_storage_fraction_of_fp16=args.max_storage_fraction,
        keep_fractions=tuple(args.keep_fractions),
    )
    sparse_plan_ms = (time.perf_counter()-start)*1000

    # Dense INT4 residual is the control from the original adaptive lattice.
    if lattice.mode == "shared_expert_lattice_plus_int4_residual":
        dense_hybrid_bytes = lattice.base_storage_bytes + lattice.residual.storage_nbytes
        dense_hybrid_error = lattice.selected_relative_error
    else:
        dense_hybrid_bytes = lattice.storage_nbytes
        dense_hybrid_error = lattice.selected_relative_error

    generator = torch.Generator().manual_seed(args.seed+900)
    inputs = torch.randn(args.batch, weights.shape[-1], generator=generator)
    indices = torch.tensor([
        [(batch_id + offset*3) % weights.shape[0] for offset in range(args.top_k)]
        for batch_id in range(args.batch)
    ])
    reference = torch.stack([
        torch.stack([weights[int(e)] @ inputs[b] for e in indices[b]])
        for b in range(args.batch)
    ])
    candidate = multi_expert_sparse_residual_forward(inputs, indices, sparse_plan)
    router = torch.rand(args.batch, args.top_k, generator=generator)
    routed_reference = (reference * router.unsqueeze(-1)).sum(dim=1)
    routed_candidate = multi_expert_sparse_residual_forward(
        inputs, indices, sparse_plan, router
    )

    # Plain INT4 full projection reference for selected token/expert pairs.
    flat_inputs = inputs.reshape(-1, inputs.shape[-1])
    all_q4 = pack_signed_int4(
        weights.reshape(-1, weights.shape[-1]), group_size=args.group_size
    )
    from matrixflow_int4 import PackedInt4Weights
    q4_outputs = torch.empty_like(reference)
    for b in range(args.batch):
        for k in range(args.top_k):
            expert = int(indices[b,k])
            start_row = expert * weights.shape[1]
            end_row = start_row + weights.shape[1]
            expert_q4 = PackedInt4Weights(
                packed=all_q4.packed[start_row:end_row],
                scales=all_q4.scales[start_row:end_row],
                shape=tuple(weights.shape[1:]),
                group_size=args.group_size,
                original_dtype="float32",
            )
            q4_outputs[b,k] = packed_int4_linear_groupwise(inputs[b], expert_q4)

    router_error = rel_error(routed_reference, routed_candidate)
    report = {
        "case": name,
        "weight_bank_shape_expert_out_in": list(weights.shape),
        "decomposition_ms": decompose_ms,
        "sparse_plan_search_ms": sparse_plan_ms,
        "dense_lattice_hybrid_control": {
            "storage_bytes": dense_hybrid_bytes,
            "weight_relative_l2_error": dense_hybrid_error,
        },
        "sparse_residual_selection": sparse_residual_storage_report(sparse_plan, weights),
        "output_errors": {
            "sparse_vs_dense_teacher_relative_l2": rel_error(reference, candidate),
            "routed_sparse_vs_dense_teacher_relative_l2": router_error,
            "plain_int4_vs_dense_teacher_relative_l2": rel_error(reference, q4_outputs),
        },
        "cpu_median_latency_ms": {
            "dense_topk": median_ms(
                lambda: torch.stack([
                    torch.stack([weights[int(e)] @ inputs[b] for e in indices[b]])
                    for b in range(args.batch)
                ]),
                args.warmup, args.iterations,
            ),
            "sparse_lattice_residual_topk": median_ms(
                lambda: multi_expert_sparse_residual_forward(inputs, indices, sparse_plan),
                args.warmup, args.iterations,
            ),
        },
        "warning": "CPU Python/PyTorch reference timing is not a performance prediction for a fused GPU kernel.",
    }
    return report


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
    parser.add_argument("--max-relative-error", type=float, default=0.04)
    parser.add_argument("--min-improvement", type=float, default=0.10)
    parser.add_argument("--max-storage-fraction", type=float, default=0.75)
    parser.add_argument("--keep-fractions", type=float, nargs="+",
                        default=[0.125,0.25,0.375,0.5,0.625,0.75,0.875,1.0])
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
    if args.rank > min(args.tile_out,args.tile_in):
        parser.error("rank must not exceed tile dimensions")
    if args.iterations < 1 or args.threads < 1 or args.warmup < 0:
        parser.error("iterations/threads must be positive and warmup non-negative")
    torch.set_num_threads(args.threads)

    structured = make_shared_bank(
        args.experts,args.out_features,args.in_features,
        args.tile_out,args.tile_in,args.rank,args.noise,args.seed,
    )
    random_weights = torch.randn(
        structured.shape,generator=torch.Generator().manual_seed(args.seed+1)
    )*0.04
    reports = [
        benchmark_case("shared_basis_plus_noise",structured,args),
        benchmark_case("unstructured_gaussian_control",random_weights,args),
    ]
    result = {
        "experiment":"Sparse block INT4 residual on 5D expert lattice",
        "device":"CPU",
        "torch_version":torch.__version__,
        "threads":torch.get_num_threads(),
        "parameters":vars(args) | {"output":str(args.output) if args.output else None},
        "reports":reports,
        "caveats":[
            "Synthetic shared-basis and unstructured banks only; no pretrained MoE checkpoint is represented.",
            "Residual tile selection currently ranks by residual L2 energy, not activation-weighted importance.",
            "Sparse residual correction is still a Python reference and can be slower than dense BLAS.",
            "The GPU kernel should use compact coordinate lists, selected-expert filtering, and fused input/output tiles.",
        ],
    }
    rendered=json.dumps(result,indent=2,default=str)
    print(rendered)
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(rendered+"\n",encoding="utf-8")
        print(f"Report written to: {args.output}")


if __name__=="__main__":
    main()

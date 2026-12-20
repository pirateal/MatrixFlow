"""CPU-first benchmark for MatrixFlow's 4D shared-basis tensor lattice."""
from __future__ import annotations
import argparse
import json
import statistics
import time
from pathlib import Path
import torch

from matrixflow_int4 import (
    compare_outputs, pack_signed_int4, packed_int4_linear_groupwise,
)
from matrixflow_tensor_lattice import (
    lattice_storage_report, tensor_lattice_decompose, tensor_lattice_linear,
)


def make_shared_basis_weight(out_features, in_features, tile_rows, tile_cols,
                             rank, noise, seed):
    if out_features % tile_rows or in_features % tile_cols:
        raise ValueError("synthetic dimensions must divide evenly into lattice tiles")
    n_rows, n_cols = out_features // tile_rows, in_features // tile_cols
    generator = torch.Generator().manual_seed(seed)
    row_bases = [
        torch.linalg.qr(torch.randn(tile_rows, rank, generator=generator)).Q
        for _ in range(n_rows)
    ]
    col_bases = [
        torch.linalg.qr(torch.randn(tile_cols, rank, generator=generator)).Q.T
        for _ in range(n_cols)
    ]
    weight = torch.zeros(out_features, in_features)
    for i in range(n_rows):
        for j in range(n_cols):
            core = torch.randn(rank, rank, generator=generator) * 0.1
            weight[i*tile_rows:(i+1)*tile_rows, j*tile_cols:(j+1)*tile_cols] = (
                row_bases[i] @ core @ col_bases[j]
            )
    if noise:
        weight += noise * torch.randn(weight.shape, generator=generator)
    return weight


def median_ms(fn, warmup, iterations):
    for _ in range(warmup):
        fn()
    samples = []
    for _ in range(iterations):
        start = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - start) * 1000.0)
    return statistics.median(samples)


def benchmark_one(name, weight, args):
    weight = weight.detach().cpu().float().contiguous()
    out_features, in_features = weight.shape
    generator = torch.Generator().manual_seed(20261220 + out_features + in_features)
    x1 = torch.randn(in_features, generator=generator)
    x8 = torch.randn(8, in_features, generator=generator)

    build_start = time.perf_counter()
    lattice = tensor_lattice_decompose(
        weight, tile_rows=args.tile_rows, tile_cols=args.tile_cols,
        rank_out=args.rank_out, rank_in=args.rank_in,
        alternating_passes=args.passes, residual_group_size=args.group_size,
    )
    build_ms = (time.perf_counter() - build_start) * 1000.0

    packed = pack_signed_int4(weight, group_size=args.group_size)
    dense1, dense8 = x1 @ weight.T, x8 @ weight.T
    int4_1 = packed_int4_linear_groupwise(x1, packed)
    int4_8 = packed_int4_linear_groupwise(x8, packed)
    lattice1 = tensor_lattice_linear(x1, lattice)
    lattice8 = tensor_lattice_linear(x8, lattice)
    fp16_bytes = weight.numel() * 2

    return {
        "matrix": name,
        "weight_shape_out_in": [out_features, in_features],
        "decomposition_build_ms": build_ms,
        "selected_lattice": lattice_storage_report(lattice, weight),
        "plain_int4": {
            "storage_bytes": packed.storage_nbytes,
            "storage_ratio_vs_fp16": fp16_bytes / packed.storage_nbytes,
            "output_error_vs_fp32": compare_outputs(dense1, int4_1),
        },
        "output_error_vs_fp32": {
            "lattice_batch_1": compare_outputs(dense1, lattice1),
            "int4_batch_1": compare_outputs(dense1, int4_1),
            "lattice_batch_8": compare_outputs(dense8, lattice8),
            "int4_batch_8": compare_outputs(dense8, int4_8),
        },
        "cpu_median_latency_ms": {
            "batch_1_dense_fp32": median_ms(lambda: x1 @ weight.T, args.warmup, args.iterations),
            "batch_1_packed_int4": median_ms(
                lambda: packed_int4_linear_groupwise(x1, packed), args.warmup, args.iterations
            ),
            "batch_1_tensor_lattice": median_ms(
                lambda: tensor_lattice_linear(x1, lattice), args.warmup, args.iterations
            ),
            "batch_8_dense_fp32": median_ms(lambda: x8 @ weight.T, args.warmup, args.iterations),
            "batch_8_packed_int4": median_ms(
                lambda: packed_int4_linear_groupwise(x8, packed), args.warmup, args.iterations
            ),
            "batch_8_tensor_lattice": median_ms(
                lambda: tensor_lattice_linear(x8, lattice), args.warmup, args.iterations
            ),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true",
                        help="Run OLMoE-shaped structured and random CPU controls")
    parser.add_argument("--weights-dir", type=Path, default=None)
    parser.add_argument("--hf-repo", default=None)
    parser.add_argument("--revision", default="main")
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--expert", type=int, default=0)
    parser.add_argument("--tile-rows", type=int, default=64)
    parser.add_argument("--tile-cols", type=int, default=128)
    parser.add_argument("--rank-out", type=int, default=8)
    parser.add_argument("--rank-in", type=int, default=8)
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--passes", type=int, default=2)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--structured-noise", type=float, default=0.005)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    if not args.smoke and args.weights_dir is None and args.hf_repo is None:
        parser.error("Use --smoke or provide --weights-dir / --hf-repo")
    if args.threads < 1 or args.iterations < 1 or args.warmup < 0:
        parser.error("threads/iterations must be positive and warmup non-negative")
    if args.group_size <= 0 or args.group_size % 2:
        parser.error("--group-size must be positive and even")
    if args.layer < 0 or args.expert < 0:
        parser.error("--layer and --expert must be non-negative")
    torch.set_num_threads(args.threads)

    if args.smoke:
        # OLMoE gate/up dimensions: [intermediate=1024, hidden=2048].
        structured = make_shared_basis_weight(
            1024, 2048, args.tile_rows, args.tile_cols,
            min(4, args.rank_out, args.rank_in),
            args.structured_noise, 20261220,
        )
        random = torch.randn(
            1024, 2048, generator=torch.Generator().manual_seed(20261221)
        ) * 0.04
        reports = [
            benchmark_one("synthetic_shared_multidimensional_structure", structured, args),
            benchmark_one("synthetic_unstructured_gaussian_control", random, args),
        ]
        output = {
            "mode": "synthetic_olmoe_projection_shape",
            "device": "CPU",
            "torch_version": torch.__version__,
            "cpu_threads": torch.get_num_threads(),
            "dimensions": {"gate_up_out": 1024, "hidden_in": 2048},
            "reports": reports,
            "interpretation": [
                "The structured matrix is deliberately generated from shared row/column latent bases.",
                "The Gaussian matrix checks that the selector rejects a lattice that does not earn its storage overhead.",
                "Synthetic structure is a mechanism test, not evidence that a pretrained model has the same structure.",
                "CPU timings are reference measurements, not a GPU performance prediction; a fused GPU contraction is a separate implementation.",
            ],
        }
    else:
        from run_olmoe_expert import load_expert_weights
        weights = load_expert_weights(
            args.layer, args.expert, args.weights_dir, args.hf_repo, args.revision
        )
        reports = [benchmark_one(name, weight, args) for name, weight in weights.items()]
        output = {
            "mode": "real_olmoe_expert_cpu",
            "model_repo": args.hf_repo or str(args.weights_dir),
            "layer": args.layer,
            "expert": args.expert,
            "device": "CPU",
            "torch_version": torch.__version__,
            "cpu_threads": torch.get_num_threads(),
            "reports": reports,
            "interpretation": [
                "This path uses real checkpoint tensors for one expert's gate/up/down projections.",
                "The input vectors are deterministic Gaussian probes, not captured model activations.",
                "Run a later calibration pass using representative hidden states before drawing conclusions about model quality.",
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

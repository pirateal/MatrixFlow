"""Benchmark the MatrixFlow packed-INT4 CUDA GEMV against PyTorch FP16.

Synthetic mode is a quick CUDA smoke/benchmark. Real mode downloads or reads only
the safetensors shard containing one OLMoE expert's gate/up/down matrices.
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from matrixflow_int4 import (
    compare_outputs,
    pack_signed_int4,
    packed_int4_linear_groupwise,
    tensor_bytes,
)
from matrixflow_int4_cuda import cuda_backend_available, packed_int4_gemv_cuda
from run_olmoe_expert import load_expert_weights


PROJECTIONS = ("gate_proj", "up_proj", "down_proj")


def median_latency(fn, warmup: int, iterations: int) -> dict:
    """Return CUDA-event kernel time and synchronized wall latency."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    gpu_samples = []
    wall_samples = []
    for _ in range(iterations):
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        wall_start = time.perf_counter()
        start_event.record()
        fn()
        end_event.record()
        end_event.synchronize()
        wall_samples.append((time.perf_counter() - wall_start) * 1000.0)
        gpu_samples.append(start_event.elapsed_time(end_event))

    return {
        "cuda_event_median_ms": statistics.median(gpu_samples),
        "synchronized_wall_median_ms": statistics.median(wall_samples),
    }


def make_synthetic_weights(hidden: int, intermediate: int) -> dict[str, torch.Tensor]:
    generator = torch.Generator(device="cpu").manual_seed(20261220)
    return {
        "gate_proj": torch.randn(intermediate, hidden, generator=generator) * 0.04,
        "up_proj": torch.randn(intermediate, hidden, generator=generator) * 0.04,
        "down_proj": torch.randn(hidden, intermediate, generator=generator) * 0.04,
    }


@torch.inference_mode()
def run_benchmark(
    weights_cpu: dict[str, torch.Tensor],
    device: torch.device,
    group_size: int,
    warmup: int,
    iterations: int,
    mode: str,
    model_repo: str | None,
    layer: int,
    expert: int,
) -> dict:
    weights_fp32 = {
        name: tensor.to(device=device, dtype=torch.float32).contiguous()
        for name, tensor in weights_cpu.items()
    }
    weights_fp16 = {
        name: tensor.to(dtype=torch.float16).contiguous()
        for name, tensor in weights_fp32.items()
    }
    packed_weights = {
        name: pack_signed_int4(weight, group_size=group_size)
        for name, weight in weights_fp32.items()
    }

    hidden = weights_fp32["gate_proj"].shape[1]
    intermediate = weights_fp32["gate_proj"].shape[0]
    gen = torch.Generator(device="cpu").manual_seed(20261221)
    x = torch.randn(hidden, generator=gen).to(device=device, dtype=torch.float16)
    z = torch.randn(intermediate, generator=gen).to(device=device, dtype=torch.float16)
    projection_inputs = {
        "gate_proj": x,
        "up_proj": x,
        "down_proj": z,
    }

    reports = []
    for name in PROJECTIONS:
        activation = projection_inputs[name]
        packed = packed_weights[name]
        dense_weight = weights_fp16[name]

        kernel_fn = lambda a=activation, p=packed: packed_int4_gemv_cuda(a, p)
        dense_fn = lambda a=activation, w=dense_weight: F.linear(a, w)
        candidate = kernel_fn()
        dense = dense_fn()
        packed_reference = packed_int4_linear_groupwise(activation.float(), packed)

        if not torch.allclose(candidate, packed_reference, rtol=5e-4, atol=5e-4):
            raise AssertionError(
                f"{name}: CUDA kernel disagrees with the PyTorch packed reference"
            )

        reports.append({
            "projection": name,
            "weight_shape_out_in": list(weights_fp32[name].shape),
            "source_weight_dtype": str(weights_cpu[name].dtype),
            "packed_bytes_including_scales": packed.storage_nbytes,
            "source_weight_bytes": tensor_bytes(weights_cpu[name]),
            "fp16_weight_bytes": tensor_bytes(dense_weight),
            "storage_ratio_fp16_to_packed": (
                tensor_bytes(dense_weight) / packed.storage_nbytes
            ),
            "cuda_kernel_error_vs_packed_torch_reference": compare_outputs(
                packed_reference, candidate
            ),
            "cuda_kernel_error_vs_dense_fp16": compare_outputs(dense, candidate),
            "matrixflow_cuda_int4": median_latency(
                kernel_fn, warmup=warmup, iterations=iterations
            ),
            "pytorch_fp16": median_latency(
                dense_fn, warmup=warmup, iterations=iterations
            ),
        })

    # Full expert MLP path: two independent projections, SiLU*up, then down.
    # The activation is cast back to FP16 at the intermediate boundary.
    def matrixflow_expert():
        gate = packed_int4_gemv_cuda(x, packed_weights["gate_proj"])
        up = packed_int4_gemv_cuda(x, packed_weights["up_proj"])
        intermediate_activation = (F.silu(gate) * up).to(torch.float16).contiguous()
        return packed_int4_gemv_cuda(
            intermediate_activation, packed_weights["down_proj"]
        )

    gate_ref = F.linear(x, weights_fp16["gate_proj"])
    up_ref = F.linear(x, weights_fp16["up_proj"])
    dense_expert_output = F.linear(
        F.silu(gate_ref) * up_ref, weights_fp16["down_proj"]
    )
    matrixflow_expert_output = matrixflow_expert()

    total_packed_bytes = sum(item.storage_nbytes for item in packed_weights.values())
    total_fp16_bytes = sum(tensor_bytes(item) for item in weights_fp16.values())
    total_fp32_bytes = sum(tensor_bytes(item) for item in weights_fp32.values())

    return {
        "mode": mode,
        "model_repo": model_repo,
        "layer": layer,
        "expert": expert,
        "device": torch.cuda.get_device_name(device),
        "torch_version": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "dimensions": {"hidden": hidden, "intermediate": intermediate},
        "group_size": group_size,
        "projection_reports": reports,
        "full_expert_error_vs_dense_fp16": compare_outputs(
            dense_expert_output.float(), matrixflow_expert_output
        ),
        "full_expert_matrixflow_cuda_int4": median_latency(
            matrixflow_expert, warmup=warmup, iterations=iterations
        ),
        "total_fp16_weight_bytes": total_fp16_bytes,
        "total_fp32_weight_bytes": total_fp32_bytes,
        "total_packed_weight_bytes_including_scales": total_packed_bytes,
        "storage_ratio_fp16_to_packed": total_fp16_bytes / total_packed_bytes,
        "storage_ratio_fp32_to_packed": total_fp32_bytes / total_packed_bytes,
        "notes": [
            "The kernel reads packed signed-INT4 weights and FP16 group scales directly.",
            "CUDA-event time measures GPU work; synchronized wall time includes Python/DLPack/launch overhead.",
            "Dense baseline is PyTorch FP16 linear, not a hand-written or deliberately unoptimized baseline.",
            "The full expert path still launches three projection kernels plus a PyTorch activation operation; it is not yet one fused MoE kernel.",
            "Synthetic mode is not evidence of model quality. Real mode evaluates one selected checkpoint expert only.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true",
                        help="Use synthetic OLMoE-sized weights; no checkpoint download")
    parser.add_argument("--weights-dir", type=Path, default=None)
    parser.add_argument("--hf-repo", default="allenai/OLMoE-1B-7B-0125-Instruct")
    parser.add_argument("--revision", default="main")
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--expert", type=int, default=0)
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument("--output", type=Path, default=None,
                        help="Optional path for the JSON report")
    args = parser.parse_args()

    if not cuda_backend_available():
        raise RuntimeError(
            "This benchmark requires a working PyTorch CUDA installation and CuPy."
        )
    if args.group_size <= 0 or args.group_size % 2:
        parser.error("--group-size must be a positive even number")
    if args.warmup < 0 or args.iterations < 1:
        parser.error("--warmup must be >= 0 and --iterations must be >= 1")
    if args.layer < 0 or args.expert < 0:
        parser.error("--layer and --expert must be non-negative")

    device = torch.device("cuda")
    if args.smoke:
        weights = make_synthetic_weights(hidden=2048, intermediate=1024)
        mode = "synthetic_olmoe_shape"
        model_repo = None
    else:
        weights = load_expert_weights(
            args.layer, args.expert, args.weights_dir, args.hf_repo, args.revision
        )
        mode = "real_olmoe_expert"
        model_repo = args.hf_repo or str(args.weights_dir)

    report = run_benchmark(
        weights_cpu=weights,
        device=device,
        group_size=args.group_size,
        warmup=args.warmup,
        iterations=args.iterations,
        mode=mode,
        model_repo=model_repo,
        layer=args.layer,
        expert=args.expert,
    )
    rendered = json.dumps(report, indent=2)
    print(rendered)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
        print(f"Report written to: {args.output}")


if __name__ == "__main__":
    main()

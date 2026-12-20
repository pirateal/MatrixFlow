"""Run one real OLMoE expert's gate/up/down projections through MatrixFlow tiles."""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Dict
import sys

# Make repository-root modules (including the existing MatrixDSP package) importable.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
import torch.nn.functional as F

from matrixflow_int4 import compare_outputs, dequantize, pack_signed_int4, packed_int4_linear, packed_int4_linear_groupwise, tensor_bytes

PROJECTIONS = ("gate_proj", "up_proj", "down_proj")


def choose_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested, but torch.cuda.is_available() is false")
    return device


def load_index(weights_dir: Path | None, hf_repo: str | None, revision: str):
    index_path = None
    if weights_dir is not None:
        candidate = weights_dir / "model.safetensors.index.json"
        if candidate.exists():
            index_path = candidate
    if index_path is None and hf_repo:
        try:
            from huggingface_hub import hf_hub_download
        except ImportError as exc:
            raise RuntimeError("Install huggingface_hub: pip install huggingface_hub") from exc
        index_path = Path(hf_hub_download(
            repo_id=hf_repo, filename="model.safetensors.index.json", revision=revision
        ))
    if index_path is None:
        raise FileNotFoundError(
            "Could not find model.safetensors.index.json; supply --weights-dir or --hf-repo."
        )
    with index_path.open("r", encoding="utf-8") as handle:
        index = json.load(handle)
    return index, index_path.parent


def resolve_shard(shard_name: str, snapshot_dir: Path,
                  hf_repo: str | None, revision: str) -> Path:
    local = snapshot_dir / shard_name
    if local.exists():
        return local
    if not hf_repo:
        raise FileNotFoundError(f"Missing shard {local}; pass --hf-repo to download it.")
    from huggingface_hub import hf_hub_download
    return Path(hf_hub_download(
        repo_id=hf_repo, filename=shard_name, revision=revision
    ))


def load_expert_weights(layer: int, expert: int, weights_dir: Path | None,
                        hf_repo: str | None, revision: str) -> Dict[str, torch.Tensor]:
    try:
        from safetensors import safe_open
    except ImportError as exc:
        raise RuntimeError("Install safetensors: pip install safetensors") from exc

    index, snapshot_dir = load_index(weights_dir, hf_repo, revision)
    weight_map = index.get("weight_map", {})
    result = {}
    for projection in PROJECTIONS:
        key = f"model.layers.{layer}.mlp.experts.{expert}.{projection}.weight"
        if key not in weight_map:
            raise KeyError(f"Tensor {key!r} is absent from this checkpoint index.")
        shard = resolve_shard(weight_map[key], snapshot_dir, hf_repo, revision)
        with safe_open(str(shard), framework="pt", device="cpu") as handle:
            if key not in handle.keys():
                raise KeyError(f"Index points to {shard}, but tensor {key} is absent.")
            result[projection] = handle.get_tensor(key).contiguous()
    return result


def timed_call(fn, device: torch.device, iterations: int) -> float:
    for _ in range(3):
        fn()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    samples = []
    for _ in range(iterations):
        start = time.perf_counter()
        fn()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        samples.append((time.perf_counter() - start) * 1000.0)
    return statistics.median(samples)


def timed_cupy_call(fn, cp, iterations: int) -> float:
    for _ in range(3):
        fn()
    cp.cuda.Stream.null.synchronize()
    samples = []
    for _ in range(iterations):
        start = time.perf_counter()
        fn()
        cp.cuda.Stream.null.synchronize()
        samples.append((time.perf_counter() - start) * 1000.0)
    return statistics.median(samples)


def projection_report(name: str, weight: torch.Tensor, inputs: torch.Tensor,
                      device: torch.device, group_size: int, output_tile: int,
                      iterations: int):
    source_dtype = str(weight.dtype)
    source_weight_bytes = tensor_bytes(weight)
    weight = weight.to(device=device, dtype=torch.float32)
    inputs = inputs.to(device=device, dtype=torch.float32)
    packed = pack_signed_int4(weight, group_size)
    reference_fn = lambda: F.linear(inputs, weight)
    matrixflow_fn = lambda: packed_int4_linear(inputs, packed, output_tile)
    groupwise_fn = lambda: packed_int4_linear_groupwise(inputs, packed)
    reference, candidate, groupwise_candidate = reference_fn(), matrixflow_fn(), groupwise_fn()

    report = {
        "projection": name,
        "weight_shape_out_in": list(weight.shape),
        "group_size": group_size,
        "source_weight_dtype": source_dtype,
        "reference_weight_bytes_source_dtype": source_weight_bytes,
        "reference_weight_bytes_fp32": tensor_bytes(weight),
        "packed_weight_bytes_including_scales": packed.storage_nbytes,
        "storage_ratio_source_dtype_to_packed": source_weight_bytes / packed.storage_nbytes,
        "storage_ratio_fp32_to_packed": tensor_bytes(weight) / packed.storage_nbytes,
        "quantized_weight_error": compare_outputs(weight, dequantize(packed)),
        "output_error_vs_fp32": compare_outputs(reference, candidate),
        "groupwise_output_error_vs_fp32": compare_outputs(reference, groupwise_candidate),
        "matrixflow_tiled_median_ms": timed_call(matrixflow_fn, device, iterations),
        "matrixflow_groupwise_median_ms": timed_call(groupwise_fn, device, iterations),
        "torch_fp32_median_ms": timed_call(reference_fn, device, iterations),
    }

    # Exercise the existing MatrixDSP CuPy MAC. Conversion is done outside timing.
    try:
        import cupy as cp
        from MatrixDSP.src.matrix_mac import matrix_mac

        x_cp = cp.asarray(inputs.detach().cpu().numpy())
        w_cp = cp.asarray(weight.detach().cpu().numpy().T)
        cp.cuda.Stream.null.synchronize()

        def matrixdsp_fn():
            return matrix_mac(x_cp, w_cp)

        dsp_result = matrixdsp_fn()
        cp.cuda.Stream.null.synchronize()
        dsp_tensor = torch.as_tensor(
            cp.asnumpy(dsp_result), dtype=torch.float32, device=device
        )
        report["matrixdsp_output_error_vs_torch"] = compare_outputs(reference, dsp_tensor)
        report["matrixdsp_median_ms"] = timed_cupy_call(matrixdsp_fn, cp, iterations)
    except ImportError:
        report["matrixdsp_status"] = "CuPy not installed; MatrixDSP MAC not run"
    except Exception as exc:
        report["matrixdsp_status"] = f"not run: {type(exc).__name__}: {exc}"
    return report, packed


def run_smoke_test(device: torch.device, group_size: int,
                   output_tile: int, iterations: int):
    # Small fixed-seed dimensions validate the engine path without a model download.
    generator = torch.Generator(device="cpu").manual_seed(20261220)
    hidden, intermediate = 256, 128
    x = torch.randn(hidden, generator=generator)
    x_intermediate = torch.randn(intermediate, generator=generator)
    weights = {
        "gate_proj": torch.randn(intermediate, hidden, generator=generator) * 0.04,
        "up_proj": torch.randn(intermediate, hidden, generator=generator) * 0.04,
        "down_proj": torch.randn(hidden, intermediate, generator=generator) * 0.04,
    }
    reports, packed_weights = [], {}
    for name in PROJECTIONS:
        inp = x if name != "down_proj" else x_intermediate
        report, packed = projection_report(
            name, weights[name], inp, device, group_size, output_tile, iterations
        )
        reports.append(report)
        packed_weights[name] = packed

    x_device = x.to(device)
    gate_ref = F.linear(x_device, weights["gate_proj"].to(device))
    up_ref = F.linear(x_device, weights["up_proj"].to(device))
    ref_output = F.linear(
        F.silu(gate_ref) * up_ref, weights["down_proj"].to(device)
    )
    gate = packed_int4_linear(x_device, packed_weights["gate_proj"], output_tile)
    up = packed_int4_linear(x_device, packed_weights["up_proj"], output_tile)
    candidate = packed_int4_linear(
        F.silu(gate) * up, packed_weights["down_proj"], output_tile
    )
    return {
        "mode": "synthetic_smoke_test",
        "device": str(device),
        "expert_shape": {"hidden": hidden, "intermediate": intermediate},
        "projection_reports": reports,
        "full_gate_silu_up_down_error": compare_outputs(ref_output, candidate),
        "note": "Synthetic tensors validate the execution path, not model quality or speed.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights-dir", type=Path, default=None,
                        help="Local Hugging Face snapshot directory")
    parser.add_argument("--hf-repo", default=None,
                        help="Optional Hugging Face repo; downloads required shard(s)")
    parser.add_argument("--revision", default="main")
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--expert", type=int, default=0)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--output-tile", type=int, default=256)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--smoke", action="store_true",
                        help="Run synthetic validation without model downloads")
    args = parser.parse_args()

    if args.iterations < 1:
        parser.error("--iterations must be at least 1")
    if args.layer < 0 or args.expert < 0:
        parser.error("--layer and --expert must be non-negative")
    if args.group_size <= 0 or args.group_size % 2:
        parser.error("--group-size must be a positive even number")

    device = choose_device(args.device)
    if args.smoke or (args.weights_dir is None and args.hf_repo is None):
        result = run_smoke_test(device, args.group_size, args.output_tile, args.iterations)
    else:
        weights = load_expert_weights(
            args.layer, args.expert, args.weights_dir, args.hf_repo, args.revision
        )
        reports, packed_weights = [], {}
        for name in PROJECTIONS:
            weight = weights[name]
            gen = torch.Generator(device="cpu").manual_seed(20261220 + len(name))
            projection_input = torch.randn(weight.shape[1], generator=gen)
            report, packed = projection_report(
                name, weight, projection_input, device,
                args.group_size, args.output_tile, args.iterations
            )
            reports.append(report)
            packed_weights[name] = packed

        # Correct end-to-end single-token expert MLP: gate/up share x; down
        # consumes the nonlinear intermediate vector.
        hidden_size = weights["gate_proj"].shape[1]
        x_cpu = torch.randn(hidden_size, generator=torch.Generator().manual_seed(20261220))
        real_weights = {
            name: weights[name].to(device=device, dtype=torch.float32)
            for name in PROJECTIONS
        }
        x_device = x_cpu.to(device)
        ref_gate = F.linear(x_device, real_weights["gate_proj"])
        ref_up = F.linear(x_device, real_weights["up_proj"])
        ref_output = F.linear(
            F.silu(ref_gate) * ref_up, real_weights["down_proj"]
        )
        mf_gate = packed_int4_linear(x_device, packed_weights["gate_proj"], args.output_tile)
        mf_up = packed_int4_linear(x_device, packed_weights["up_proj"], args.output_tile)
        mf_output = packed_int4_linear(
            F.silu(mf_gate) * mf_up, packed_weights["down_proj"], args.output_tile
        )
        result = {
            "mode": "real_olmoe_expert",
            "model_repo": args.hf_repo or str(args.weights_dir),
            "layer": args.layer,
            "expert": args.expert,
            "device": str(device),
            "projection_reports": reports,
            "full_gate_silu_up_down_error": compare_outputs(ref_output, mf_output),
            "packed_weights_total_bytes": sum(p.storage_nbytes for p in packed_weights.values()),
            "original_weights_source_dtype_total_bytes": sum(tensor_bytes(w) for w in weights.values()),
            "original_weights_fp32_total_bytes": sum(tensor_bytes(w) for w in real_weights.values()),
            "note": "Single-token single-expert test only; no router or full-model inference is included.",
        }

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

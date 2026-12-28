"""Small CPU-only LoRA pilot for MatrixFlow.

This is a synthetic, deterministic systems test, not language-model fine-tuning.
A frozen base linear layer is adapted with trainable low-rank A/B matrices.
The trained adapter is also evaluated after 16-level affine quantization.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import torch


def lattice16(tensor: torch.Tensor) -> torch.Tensor:
    """Affine 4-bit (16-level) quantize/dequantize; not IEEE FP4."""
    lo = tensor.min()
    hi = tensor.max()
    if torch.isclose(hi, lo):
        return tensor.clone()
    scale = (hi - lo) / 15.0
    codes = torch.clamp(torch.round((tensor - lo) / scale), 0, 15)
    return codes * scale + lo


def run(steps: int = 250, seed: int = 20261229) -> dict:
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    device = torch.device("cpu")

    n_in, n_out, rank = 16, 12, 2
    alpha = 4.0
    scale = alpha / rank
    samples = 512

    # Fixed base mapping and a known low-rank target update.
    base = torch.randn(n_out, n_in, device=device) * 0.15
    true_a = torch.randn(rank, n_in, device=device) * 0.12
    true_b = torch.randn(n_out, rank, device=device) * 0.12
    target_weight = base + scale * (true_b @ true_a)

    x_train = torch.randn(samples, n_in, device=device)
    y_train = x_train @ target_weight.T
    x_test = torch.randn(128, n_in, device=device)
    y_test = x_test @ target_weight.T

    # Train only low-rank adapter matrices. Base weights stay frozen.
    a = torch.nn.Parameter(torch.randn(rank, n_in, device=device) * 0.02)
    b = torch.nn.Parameter(torch.zeros(n_out, rank, device=device))
    base.requires_grad_(False)
    optimizer = torch.optim.Adam([a, b], lr=0.035)

    with torch.no_grad():
        initial = x_test @ (base + scale * (b @ a)).T
        initial_mse = torch.mean((initial - y_test) ** 2).item()

    start = time.perf_counter()
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        prediction = x_train @ (base + scale * (b @ a)).T
        loss = torch.mean((prediction - y_train) ** 2)
        loss.backward()
        optimizer.step()
    train_seconds = time.perf_counter() - start

    with torch.no_grad():
        fp32_prediction = x_test @ (base + scale * (b @ a)).T
        fp32_mse = torch.mean((fp32_prediction - y_test) ** 2).item()
        qa, qb = lattice16(a), lattice16(b)
        lattice_prediction = x_test @ (base + scale * (qb @ qa)).T
        lattice_mse = torch.mean((lattice_prediction - y_test) ** 2).item()

    trainable = a.numel() + b.numel()
    full_matrix = n_out * n_in
    result = {
        "status": "pass" if fp32_mse < initial_mse and torch.isfinite(torch.tensor(lattice_mse)) else "fail",
        "device": str(device),
        "seed": seed,
        "steps": steps,
        "train_seconds": round(train_seconds, 6),
        "initial_test_mse": initial_mse,
        "test_mse_fp32": fp32_mse,
        "test_mse_lattice16_adapter": lattice_mse,
        "lattice16_mse_delta": lattice_mse - fp32_mse,
        "input_features": n_in,
        "output_features": n_out,
        "rank": rank,
        "trainable_adapter_parameters": trainable,
        "full_matrix_parameters": full_matrix,
        "adapter_parameter_fraction": trainable / full_matrix,
        "fp32_adapter_bytes": trainable * 4,
        "packed_4bit_adapter_payload_bytes": (trainable + 1) // 2,
        "base_weights_frozen": base.grad is None,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "interpretation": "Synthetic CPU LoRA mechanics test; not an LLM fine-tuning benchmark. Lattice16 is affine 4-bit quantization, not IEEE FP4; payload excludes scale metadata.",
    }
    if result["status"] != "pass" or not result["base_weights_frozen"]:
        raise RuntimeError(f"LoRA pilot validation failed: {result}")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=250)
    parser.add_argument("--seed", type=int, default=20261229)
    parser.add_argument("--output", default="lora_cpu_result.json")
    args = parser.parse_args()
    report = run(args.steps, args.seed)
    Path(args.output).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))

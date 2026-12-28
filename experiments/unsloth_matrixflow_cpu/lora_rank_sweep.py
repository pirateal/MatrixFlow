"""Deterministic CPU LoRA rank/seed experiment for GitHub runner matrix."""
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


def lattice16(x):
    lo, hi = x.min(), x.max()
    if torch.isclose(hi, lo):
        return x.clone()
    step = (hi - lo) / 15.0
    return torch.clamp(torch.round((x - lo) / step), 0, 15) * step + lo


def run(rank: int, seed: int, steps: int = 300):
    if rank not in (1, 2, 4, 8):
        raise ValueError("rank must be one of 1, 2, 4, 8")
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    ni, no, true_rank, n = 16, 12, 2, 512
    alpha = 4.0
    base = torch.randn(no, ni) * 0.15
    ta = torch.randn(true_rank, ni) * 0.12
    tb = torch.randn(no, true_rank) * 0.12
    target = base + (alpha / true_rank) * (tb @ ta)
    xt, xv = torch.randn(n, ni), torch.randn(128, ni)
    yt, yv = xt @ target.T, xv @ target.T
    a = torch.nn.Parameter(torch.randn(rank, ni) * 0.02)
    b = torch.nn.Parameter(torch.zeros(no, rank))
    base.requires_grad_(False)
    opt = torch.optim.Adam([a, b], lr=0.035)
    with torch.no_grad():
        initial = torch.mean((xv @ (base + (alpha / rank) * (b @ a)).T - yv) ** 2).item()
    start = time.perf_counter()
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        pred = xt @ (base + (alpha / rank) * (b @ a)).T
        loss = torch.mean((pred - yt) ** 2)
        loss.backward()
        opt.step()
    elapsed = time.perf_counter() - start
    with torch.no_grad():
        pred = xv @ (base + (alpha / rank) * (b @ a)).T
        fp32 = torch.mean((pred - yv) ** 2).item()
        qpred = xv @ (base + (alpha / rank) * (lattice16(b) @ lattice16(a))).T
        qerr = torch.mean((qpred - yv) ** 2).item()
    params = a.numel() + b.numel()
    return {
        "status": "pass" if fp32 < initial and torch.isfinite(torch.tensor(qerr)) and base.grad is None else "fail",
        "rank": rank, "seed": seed, "steps": steps, "train_seconds": round(elapsed, 6),
        "initial_test_mse": initial, "test_mse_fp32": fp32, "test_mse_lattice16": qerr,
        "quantization_error_delta": qerr - fp32, "adapter_parameters": params,
        "full_matrix_parameters": ni * no, "adapter_parameter_fraction": params / (ni * no),
        "fp32_adapter_bytes": params * 4, "packed_4bit_payload_bytes": (params + 1) // 2,
        "base_weights_frozen": base.grad is None, "device": "cpu",
        "python": platform.python_version(), "torch": torch.__version__,
        "note": "Synthetic regression, not LLM fine-tuning. Lattice16 is affine 4-bit quantization, not IEEE FP4; payload excludes scale metadata."
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--rank", type=int, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--output", default="result.json")
    args = p.parse_args()
    result = run(args.rank, args.seed, args.steps)
    Path(args.output).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    if result["status"] != "pass":
        raise SystemExit("experiment validation failed")

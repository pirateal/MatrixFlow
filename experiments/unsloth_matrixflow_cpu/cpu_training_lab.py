#!/usr/bin/env python3
"""Small deterministic CPU training workload for the MatrixFlow runner lab.

This is a framework-independent reference experiment. The 4-bit path is a
16-level affine lattice (codes 0..15), not IEEE FP4 or a claim of lossless
compression. It measures the accuracy/storage trade-off after training.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np

CONFIGS = [
    {"hidden": 16, "learning_rate": 0.05, "epochs": 120},
    {"hidden": 8, "learning_rate": 0.05, "epochs": 120},
    {"hidden": 32, "learning_rate": 0.05, "epochs": 120},
    {"hidden": 16, "learning_rate": 0.02, "epochs": 120},
    {"hidden": 16, "learning_rate": 0.08, "epochs": 120},
    {"hidden": 24, "learning_rate": 0.05, "epochs": 120},
    {"hidden": 16, "learning_rate": 0.05, "epochs": 80},
    {"hidden": 16, "learning_rate": 0.05, "epochs": 160},
]


def make_data(seed: int, count: int = 512):
    rng = np.random.default_rng(seed)
    x = rng.uniform(-math.pi, math.pi, size=(count, 1)).astype(np.float32)
    y = (0.65 * np.sin(x) + 0.25 * np.cos(2.0 * x)).astype(np.float32)
    order = rng.permutation(count)
    split = int(count * 0.8)
    return x[order[:split]], y[order[:split]], x[order[split:]], y[order[split:]]


def train(config: dict, seed: int):
    x_train, y_train, x_test, y_test = make_data(seed)
    rng = np.random.default_rng(seed + 1000)
    hidden = config["hidden"]
    w1 = rng.normal(0, 0.45, size=(1, hidden)).astype(np.float32)
    b1 = np.zeros((1, hidden), dtype=np.float32)
    w2 = rng.normal(0, 0.25, size=(hidden, 1)).astype(np.float32)
    b2 = np.zeros((1, 1), dtype=np.float32)
    lr = config["learning_rate"]
    start = time.perf_counter()

    for _ in range(config["epochs"]):
        z1 = x_train @ w1 + b1
        h = np.tanh(z1)
        prediction = h @ w2 + b2
        error = prediction - y_train
        dz2 = (2.0 / len(x_train)) * error
        grad_w2 = h.T @ dz2
        grad_b2 = np.sum(dz2, axis=0, keepdims=True)
        dz1 = (dz2 @ w2.T) * (1.0 - h * h)
        grad_w1 = x_train.T @ dz1
        grad_b1 = np.sum(dz1, axis=0, keepdims=True)
        w2 -= lr * grad_w2
        b2 -= lr * grad_b2
        w1 -= lr * grad_w1
        b1 -= lr * grad_b1

    elapsed = time.perf_counter() - start
    fp32_prediction = np.tanh(x_test @ w1 + b1) @ w2 + b2
    fp32_mse = float(np.mean((fp32_prediction - y_test) ** 2))

    q_w1, w1_min, w1_scale = lattice16_encode(w1)
    q_b1, b1_min, b1_scale = lattice16_encode(b1)
    q_w2, w2_min, w2_scale = lattice16_encode(w2)
    q_b2, b2_min, b2_scale = lattice16_encode(b2)
    restored = (
        np.tanh(
            x_test @ lattice16_decode(q_w1, w1_min, w1_scale)
            + lattice16_decode(q_b1, b1_min, b1_scale)
        )
        @ lattice16_decode(q_w2, w2_min, w2_scale)
        + lattice16_decode(q_b2, b2_min, b2_scale)
    )
    lattice_mse = float(np.mean((restored - y_test) ** 2))
    return {
        "worker_id": None,
        "seed": seed,
        "config": config,
        "train_seconds": round(elapsed, 6),
        "test_mse_fp32": fp32_mse,
        "test_mse_lattice16": lattice_mse,
        "lattice16_mse_delta": lattice_mse - fp32_mse,
        "weight_count": int(w1.size + b1.size + w2.size + b2.size),
        "fp32_weight_bytes": int((w1.nbytes + b1.nbytes + w2.nbytes + b2.nbytes)),
        "lattice16_payload_bytes": int((w1.size + b1.size + w2.size + b2.size + 1) // 2 + 4 * 4),
        "validation": "pass" if np.isfinite(lattice_mse) and np.isfinite(fp32_mse) else "fail",
    }


def lattice16_encode(values: np.ndarray):
    lo = float(np.min(values))
    hi = float(np.max(values))
    scale = (hi - lo) / 15.0 if hi > lo else 1.0
    codes = np.rint((values - lo) / scale).clip(0, 15).astype(np.uint8)
    return codes, lo, scale


def lattice16_decode(codes: np.ndarray, lo: float, scale: float):
    return (lo + codes.astype(np.float32) * scale).astype(np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker-id", type=int, required=True, choices=range(8))
    parser.add_argument("--output", default="result.json")
    args = parser.parse_args()
    config = CONFIGS[args.worker_id]
    result = train(config, seed=20261229)
    result["worker_id"] = args.worker_id
    result["runner_name"] = os.environ.get("RUNNER_NAME", "local")
    result["python"] = os.sys.version.split()[0]
    result["numpy"] = np.__version__
    Path(args.output).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("MATRIXFLOW_CPU_TRAINING_RESULT " + json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()

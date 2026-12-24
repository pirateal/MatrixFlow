"""Exact shared-latent fan-out experiment for MatrixFlow.

A bank of maps W[h] = A[h] @ B shares one input projection B.
The dense and factorized implementations compute the same function,
subject to floating-point rounding.
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class ExperimentResult:
    heads: int
    batch: int
    outputs: int
    inputs: int
    rank: int
    max_abs_error: float
    dense_macs: int
    shared_macs: int
    arithmetic_ratio: float
    dense_weight_elements: int
    factor_elements: int
    storage_ratio: float
    dense_median_ms: float
    shared_median_ms: float
    measured_speedup: float


def dense_apply(weights: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Apply an already materialized dense bank of maps."""
    return np.einsum("hoi,bi->hbo", weights, x)


def dense_bank(a: np.ndarray, b: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Build the exact dense bank, then apply it; correctness reference."""
    weights = np.einsum("hor,ri->hoi", a, b)
    return dense_apply(weights, x)


def shared_bank(a: np.ndarray, b: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Compute Bx once, then fan the latent representation out to each map."""
    latent = x @ b.T
    return np.einsum("hor,br->hbo", a, latent)


def run_experiment(
    heads: int = 4,
    batch: int = 8,
    outputs: int = 64,
    inputs: int = 96,
    rank: int = 8,
    repeats: int = 15,
    seed: int = 7,
) -> ExperimentResult:
    if min(heads, batch, outputs, inputs, rank, repeats) <= 0:
        raise ValueError("all dimensions and repeats must be positive")
    if rank > min(outputs, inputs):
        raise ValueError("rank must not exceed min(outputs, inputs)")

    rng = np.random.default_rng(seed)
    a = rng.standard_normal((heads, outputs, rank), dtype=np.float32)
    b = rng.standard_normal((rank, inputs), dtype=np.float32)
    x = rng.standard_normal((batch, inputs), dtype=np.float32)

    dense_weights = np.einsum("hor,ri->hoi", a, b)
    expected = dense_apply(dense_weights, x)
    actual = shared_bank(a, b, x)
    error = float(np.max(np.abs(expected - actual)))

    for _ in range(3):
        dense_apply(dense_weights, x)
        shared_bank(a, b, x)

    dense_times: list[float] = []
    shared_times: list[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        dense_apply(dense_weights, x)
        dense_times.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        shared_bank(a, b, x)
        shared_times.append((time.perf_counter() - t0) * 1000.0)

    # MACs include applying each map to each batch row; factor construction
    # is an offline representation step and is not charged to inference.
    dense_macs = heads * batch * outputs * inputs
    shared_macs = batch * rank * inputs + heads * batch * outputs * rank
    dense_elements = heads * outputs * inputs
    factor_elements = rank * inputs + heads * outputs * rank
    dense_ms = statistics.median(dense_times)
    shared_ms = statistics.median(shared_times)

    return ExperimentResult(
        heads=heads,
        batch=batch,
        outputs=outputs,
        inputs=inputs,
        rank=rank,
        max_abs_error=error,
        dense_macs=dense_macs,
        shared_macs=shared_macs,
        arithmetic_ratio=dense_macs / shared_macs,
        dense_weight_elements=dense_elements,
        factor_elements=factor_elements,
        storage_ratio=dense_elements / factor_elements,
        dense_median_ms=dense_ms,
        shared_median_ms=shared_ms,
        measured_speedup=dense_ms / shared_ms if shared_ms else float("inf"),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--outputs", type=int, default=128)
    parser.add_argument("--inputs", type=int, default=192)
    parser.add_argument("--rank", type=int, default=12)
    parser.add_argument("--repeats", type=int, default=21)
    args = parser.parse_args()

    dims = (4, 3, 16, 24, 4, 5) if args.smoke else (
        args.heads, args.batch, args.outputs, args.inputs, args.rank, args.repeats
    )
    result = run_experiment(*dims)
    print(json.dumps(asdict(result), indent=2))
    if result.max_abs_error > 2e-4:
        raise SystemExit("FAIL: shared and dense outputs exceed tolerance")


if __name__ == "__main__":
    main()

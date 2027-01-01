"""Measure exact TT storage and reconstruction on low-rank structured tensors."""
from __future__ import annotations

import argparse
import json
import statistics
import time

import numpy as np

from tensor_train import decompose, reconstruct


def low_rank_tensor(width: int, rank: int = 2) -> np.ndarray:
    shape = (2,) * width
    dense = np.zeros(shape, dtype=np.float64)
    for component in range(rank):
        factors = [
            np.array([
                1.0 + 0.07 * (axis + component),
                (-1.0 if (axis + component) % 2 else 1.0) * (0.5 + 0.03 * axis),
            ])
            for axis in range(width)
        ]
        term = factors[0]
        for factor in factors[1:]:
            term = np.multiply.outer(term, factor)
        dense += term
    return dense


def median_ms(fn, repeats: int) -> float:
    samples = []
    fn()
    for _ in range(repeats):
        start = time.perf_counter_ns()
        fn()
        samples.append((time.perf_counter_ns() - start) / 1e6)
    return statistics.median(samples)


def run_case(width: int, repeats: int) -> dict:
    dense = low_rank_tensor(width)
    train = decompose(dense, relative_cutoff=1e-12)
    rebuilt = reconstruct(train)
    error = float(np.linalg.norm(dense - rebuilt))
    if not np.allclose(rebuilt, dense, rtol=1e-10, atol=1e-10):
        raise AssertionError("TT reconstruction exceeded the requested tolerance")
    if error > train.discarded_frobenius_bound + 1e-10:
        raise AssertionError("TT reconstruction error exceeded its reported bound")
    return {
        "width": width,
        "dense_elements": int(dense.size),
        "dense_bytes": int(dense.nbytes),
        "tt_storage_elements": train.storage_elements,
        "tt_storage_bytes": int(sum(core.nbytes for core in train.cores)),
        "storage_compression_ratio": round(dense.size / train.storage_elements, 3),
        "max_bond_dimension": train.max_bond_dimension,
        "decompose_median_ms": round(
            median_ms(lambda: decompose(dense), repeats), 6
        ),
        "reconstruct_median_ms": round(
            median_ms(lambda: reconstruct(train), repeats), 6
        ),
        "discarded_frobenius_bound": train.discarded_frobenius_bound,
        "actual_reconstruction_error": error,
        "reconstruction_within_tolerance": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--widths", nargs="+", type=int, default=[8, 12, 16])
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    print(json.dumps([run_case(width, args.repeats) for width in args.widths],
                     indent=2))


if __name__ == "__main__":
    main()

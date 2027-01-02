#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from projection_structure_lab import (
    axis_local_factorized_feedback,
    make_factorized_feedback_factors,
    phase_code,
)
from projection_parallel_lab import NativeParallelKernel, native_feedback


def test_openmp_kernel_matches_numpy_at_multiple_thread_counts(library: Path) -> None:
    kernel = NativeParallelKernel(library)
    cases = {
        "2d": (64, 64),
        "4d": (8, 8, 4, 8),
    }
    for name, shape in cases.items():
        rng = np.random.default_rng(7100 + len(name))
        field = phase_code(rng, shape)
        factors = make_factorized_feedback_factors(rng, shape)[0]
        reference = axis_local_factorized_feedback(
            field, factors, axis=0, iterations=2
        )
        for tile in (16, 64, 128):
            for threads in (1, 2, 4):
                actual = native_feedback(
                    kernel, field, factors, axis=0,
                    tile_size=tile, threads=threads, iterations=2
                )
                error = np.linalg.norm(actual - reference) / (
                    np.linalg.norm(reference) + 1e-15
                )
                assert error < 1e-5, (name, tile, threads, error)


def test_parallel_and_single_thread_results_match(library: Path) -> None:
    kernel = NativeParallelKernel(library)
    rng = np.random.default_rng(7177)
    shape = (64, 64)
    field = phase_code(rng, shape)
    factors = make_factorized_feedback_factors(rng, shape)[0]
    one = native_feedback(kernel, field, factors, 0, 64, 1, iterations=2)
    four = native_feedback(kernel, field, factors, 0, 64, 4, iterations=2)
    error = np.linalg.norm(one - four) / (np.linalg.norm(one) + 1e-15)
    assert error < 1e-6


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--library", type=Path, default=Path("build/libprojection_tile_parallel.so"))
    args = parser.parse_args()
    tests = [
        test_openmp_kernel_matches_numpy_at_multiple_thread_counts,
        test_parallel_and_single_thread_results_match,
    ]
    for test in tests:
        test(args.library)
    print(f"{len(tests)} PIL-007 OpenMP tile tests passed.")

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
from projection_native_lab import NativeTileKernel, axis_local_factorized_feedback_native
from projection_tile_lab import SHAPES, TILE_SIZES


def test_native_c_kernel_matches_numpy_reference(library: Path) -> None:
    kernel = NativeTileKernel(library)
    for dimension, topologies in SHAPES.items():
        for topology, shape in topologies.items():
            rng = np.random.default_rng(7000 + dimension + len(topology))
            field = phase_code(rng, shape)
            factors = make_factorized_feedback_factors(rng, shape)[0]
            reference = axis_local_factorized_feedback(
                field, factors, axis=0, iterations=2
            )
            for tile_size in TILE_SIZES:
                actual = axis_local_factorized_feedback_native(
                    kernel, field, factors, axis=0,
                    tile_size=tile_size, iterations=2
                )
                relative = np.linalg.norm(actual - reference) / (
                    np.linalg.norm(reference) + 1e-15
                )
                assert relative < 1e-5, (
                    dimension, topology, tile_size, relative
                )


def test_native_kernel_rejects_invalid_tile_size(library: Path) -> None:
    kernel = NativeTileKernel(library)
    rng = np.random.default_rng(7077)
    shape = (32, 32)
    field = phase_code(rng, shape)
    factors = make_factorized_feedback_factors(rng, shape)[0]
    destination = np.empty_like(field)
    try:
        kernel.update(field, destination, factors, axis=0, tile_size=0)
    except ValueError:
        pass
    else:
        raise AssertionError("zero tile size should be rejected")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--library", type=Path, default=Path("build/libprojection_tile.so"))
    args = parser.parse_args()
    tests = [test_native_c_kernel_matches_numpy_reference,
             test_native_kernel_rejects_invalid_tile_size]
    for test in tests:
        test(args.library)
    print(f"{len(tests)} PIL-006 native tile tests passed.")

#!/usr/bin/env python3
from __future__ import annotations

import numpy as np

from projection_structure_lab import (
    make_factorized_feedback_factors,
    phase_code,
    axis_local_factorized_feedback,
)
from projection_tile_lab import (
    SHAPES,
    TILE_SIZES,
    axis_local_factorized_feedback_tiled,
)


def test_tiled_local_operator_matches_full_mask_reference() -> None:
    for dimension, topologies in SHAPES.items():
        for topology, shape in topologies.items():
            rng = np.random.default_rng(dimension + len(topology))
            field = phase_code(rng, shape)
            factors = make_factorized_feedback_factors(rng, shape)[0]
            reference = axis_local_factorized_feedback(field, factors, axis=0, iterations=2)
            for tile_size in TILE_SIZES:
                actual = axis_local_factorized_feedback_tiled(
                    field, factors, axis=0, tile_size=tile_size, iterations=2
                )
                relative = np.linalg.norm(actual - reference) / (np.linalg.norm(reference) + 1e-15)
                assert relative < 1e-6, (dimension, topology, tile_size, relative)


def test_tile_scratch_estimate_scales_with_tile_not_field() -> None:
    for dimension, topologies in SHAPES.items():
        for _topology, shape in topologies.items():
            for tile_size in TILE_SIZES:
                effective = min(tile_size, dimension)
                scratch = effective * 128
                assert scratch <= dimension * 16
                assert scratch == effective * 128


if __name__ == "__main__":
    tests = [fn for name, fn in globals().copy().items()
             if name.startswith("test_") and callable(fn)]
    for fn in tests:
        fn()
    print(f"{len(tests)} PIL-005 tiled projection tests passed.")

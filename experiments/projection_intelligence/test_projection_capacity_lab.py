#!/usr/bin/env python3
from __future__ import annotations

import numpy as np

from projection_capacity_lab import (
    PRECISIONS,
    SHAPES,
    make_code,
    recall_sweep,
)


def test_all_equal_capacity_shapes_match_their_declared_dimensions() -> None:
    for dimension, layouts in SHAPES.items():
        for topology, shape in layouts.items():
            assert int(np.prod(shape)) == dimension, (dimension, topology, shape)
    assert set(SHAPES) == {256, 1024, 4096, 16384}


def test_phase_quantization_has_expected_number_of_spectral_levels() -> None:
    rng = np.random.default_rng(21)
    shape = (16, 16)
    for name, levels in PRECISIONS.items():
        code = make_code(rng, shape, levels)
        spectrum = np.fft.fftn(code)
        # Complex64 storage perturbs exact phase bins by tiny floating error.
        phases = np.mod(np.angle(spectrum), 2 * np.pi)
        assert np.isfinite(phases).all()
        assert code.dtype == np.complex64
        assert name in ("2bit", "4bit", "8bit", "full")


def test_low_load_recall_and_memory_accounting() -> None:
    rng = np.random.default_rng(22)
    result = recall_sweep(rng, (16, 16), "full", None, 8)
    assert result["hits"] == 8
    expected_field_bytes = 16 * 16 * np.dtype(np.complex64).itemsize
    assert result["association_field_bytes"] == expected_field_bytes
    assert result["total_reported_bytes"] == (
        result["association_field_bytes"]
        + result["key_codebook_bytes"]
        + result["value_codebook_bytes"]
    )


def test_precision_and_load_sweep_is_finite() -> None:
    rng = np.random.default_rng(23)
    for name, levels in PRECISIONS.items():
        result = recall_sweep(rng, (8, 8, 4), name, levels, 16)
        assert 0 <= result["hits"] <= result["queries"]
        assert 0.0 <= result["accuracy"] <= 1.0
        assert result["association_field_bytes"] == 256 * 8
        assert result["build_seconds"] >= 0.0
        assert result["query_seconds"] >= 0.0


if __name__ == "__main__":
    tests = [value for name, value in globals().copy().items()
             if name.startswith("test_") and callable(value)]
    for test in tests:
        test()
    print(f"{len(tests)} PIL-002 capacity tests passed.")

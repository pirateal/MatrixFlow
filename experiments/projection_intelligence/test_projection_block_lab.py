#!/usr/bin/env python3
from __future__ import annotations

import numpy as np

from projection_block_lab import (
    block_fft,
    block_ifft,
    block_phase_projection,
    to_block_grid,
)
from projection_structure_lab import (
    phase_code,
    phase_projection,
)


def similarity(left: np.ndarray, right: np.ndarray) -> float:
    a = np.asarray(left, dtype=np.complex128).ravel()
    b = np.asarray(right, dtype=np.complex128).ravel()
    return float(abs(np.vdot(a, b)) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-15))


def test_block_fft_round_trip() -> None:
    rng = np.random.default_rng(8101)
    cases = [
        ((64, 64), (8, 8)),
        ((8, 8, 8, 8), (2, 2, 2, 2)),
        ((8, 8, 8, 8), (4, 4, 4, 4)),
    ]
    for shape, block in cases:
        field = rng.normal(size=shape) + 1j * rng.normal(size=shape)
        restored = block_ifft(block_fft(field, block), shape, block)
        relative = np.linalg.norm(restored - field) / (np.linalg.norm(field) + 1e-15)
        assert relative < 1e-12, (shape, block, relative)


def test_full_field_block_projection_matches_global_projection() -> None:
    rng = np.random.default_rng(8102)
    cases = [((64, 64), (64, 64)), ((8, 8, 8, 8), (8, 8, 8, 8))]
    for shape, block in cases:
        field = phase_code(rng, shape)
        global_result = phase_projection(field)
        block_result = block_phase_projection(field, block)
        assert np.linalg.norm(global_result - block_result) < 1e-10


def test_block_bind_unbind_recovers_single_value() -> None:
    rng = np.random.default_rng(8103)
    shape, block = (8, 8, 8, 8), (4, 4, 4, 4)
    key = block_phase_projection(phase_code(rng, shape), block)
    value = phase_code(rng, shape)
    memory = block_fft(key, block) * block_fft(value, block)
    recovered = block_ifft(memory * np.conj(block_fft(key, block)), shape, block)
    assert similarity(recovered, value) > 1.0 - 1e-6


def test_block_projection_has_unit_spectrum_inside_each_block() -> None:
    rng = np.random.default_rng(8104)
    shape, block = (64, 64), (8, 8)
    field = phase_code(rng, shape)
    projected = block_phase_projection(field, block)
    block_grid = to_block_grid(projected, block)
    spectrum = np.fft.fftn(block_grid, axes=(2, 3))
    assert np.allclose(np.abs(spectrum), 1.0, atol=1e-5)


def test_block_geometry_rejects_non_divisible_shapes() -> None:
    try:
        block_fft(np.ones((64, 64), dtype=np.complex64), (8, 7))
    except ValueError:
        pass
    else:
        raise AssertionError("non-divisible block shape should be rejected")


def test_block_local_key_preserves_unit_block_spectra() -> None:
    from projection_block_lab import block_local_key
    from projection_structure_lab import build_dataset
    rng = np.random.default_rng(8105)
    shape, block = (8, 8, 8, 8), (4, 4, 4, 4)
    dataset = build_dataset(rng, shape)
    key = block_local_key(dataset["entities"][0], 1, dataset, block)
    block_spectrum = block_fft(key, block)
    assert np.isfinite(key).all()
    assert np.allclose(np.abs(block_spectrum), 1.0, atol=1e-5)


def test_block_associative_single_fact_retrieval() -> None:
    from projection_block_lab import block_fft, block_ifft
    rng = np.random.default_rng(8106)
    shape, block = (8, 8, 8, 8), (4, 4, 4, 4)
    key = block_phase_projection(phase_code(rng, shape), block)
    value = phase_code(rng, shape)
    trace = block_fft(key, block) * block_fft(value, block)
    query = block_ifft(trace * np.conj(block_fft(key, block)), shape, block)
    assert similarity(query, value) > 1.0 - 1e-6


if __name__ == "__main__":
    tests = [
        test_block_fft_round_trip,
        test_full_field_block_projection_matches_global_projection,
        test_block_bind_unbind_recovers_single_value,
        test_block_projection_has_unit_spectrum_inside_each_block,
        test_block_geometry_rejects_non_divisible_shapes,
        test_block_local_key_preserves_unit_block_spectra,
        test_block_associative_single_fact_retrieval,
    ]
    for test in tests:
        test()
    print(f"{len(tests)} PIL-008 block-local transform tests passed.")

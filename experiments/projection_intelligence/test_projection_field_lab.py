#!/usr/bin/env python3
from __future__ import annotations

import numpy as np

from projection_field_lab import (
    TOPOLOGIES,
    bind,
    nearest_code_index,
    phase_project,
    random_phase_code,
    run_relational_chain,
    similarity,
    unbind,
)


def test_phase_codes_have_unit_norm_and_unit_spectrum() -> None:
    rng = np.random.default_rng(11)
    code = random_phase_code(rng, (4, 4, 2, 2, 2, 2))
    assert abs(np.linalg.norm(code) - 1.0) < 1e-12
    assert np.allclose(np.abs(np.fft.fftn(code)), 1.0, atol=1e-12)


def test_binding_and_unbinding_are_inverse_for_one_pair() -> None:
    rng = np.random.default_rng(12)
    key = random_phase_code(rng, (8, 8, 4))
    value = random_phase_code(rng, (8, 8, 4))
    recovered = unbind(bind(key, value), key)
    assert similarity(recovered, value) > 1.0 - 1e-12
    assert np.linalg.norm(recovered - value) < 1e-12


def test_phase_projection_is_idempotent() -> None:
    rng = np.random.default_rng(13)
    field = rng.normal(size=(4, 4, 4, 4)) + 1j * rng.normal(size=(4, 4, 4, 4))
    once = phase_project(field)
    twice = phase_project(once)
    assert np.linalg.norm(once - twice) < 1e-12
    assert abs(np.linalg.norm(once) - 1.0) < 1e-12


def test_low_load_superposition_recovers_stored_values() -> None:
    rng = np.random.default_rng(42)
    shape = (16, 16)
    keys = np.asarray([random_phase_code(rng, shape) for _ in range(8)])
    values = np.asarray([random_phase_code(rng, shape) for _ in range(8)])
    memory = np.sum(np.asarray([bind(k, v) for k, v in zip(keys, values)]), axis=0)
    hits = 0
    for index, key in enumerate(keys):
        candidate, _ = nearest_code_index(unbind(memory, key), values)
        hits += int(candidate == index)
    assert hits == 8


def test_all_requested_projection_ranks_have_equal_storage_volume() -> None:
    assert {int(np.prod(shape)) for shape in TOPOLOGIES.values()} == {256}
    assert {len(shape) for shape in TOPOLOGIES.values()} == {2, 3, 4, 6}


def test_two_hop_relational_feedback_executes_and_is_bounded() -> None:
    rng = np.random.default_rng(88)
    result = run_relational_chain(rng, "2d", (16, 16), chain_count=8, distractor_count=8)
    for key in ("hop1_accuracy", "hop2_accuracy"):
        accuracy = result["holographic_feedback"][key]
        assert 0.0 <= accuracy <= 1.0
    assert result["fact_count"] == 16


if __name__ == "__main__":
    tests = [
        value for name, value in globals().copy().items()
        if name.startswith("test_") and callable(value)
    ]
    for test in tests:
        test()
    print(f"{len(tests)} projection-field tests passed.")

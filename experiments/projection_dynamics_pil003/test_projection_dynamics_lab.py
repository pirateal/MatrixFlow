#!/usr/bin/env python3
from __future__ import annotations

import numpy as np

from projection_dynamics_lab import (
    SHAPES,
    bind,
    compose_key,
    local_transform,
    local_transform_inverse,
    project,
    run_one_case,
    unbind,
)


def test_local_butterfly_is_unitary_and_invertible_for_all_topologies() -> None:
    rng = np.random.default_rng(301)
    for shape in SHAPES.values():
        field = rng.normal(size=shape) + 1j * rng.normal(size=shape)
        transformed = local_transform(field)
        recovered = local_transform_inverse(transformed)
        assert np.linalg.norm(recovered - field) / np.linalg.norm(field) < 1e-12
        assert abs(np.linalg.norm(transformed) - np.linalg.norm(field)) < 1e-10


def test_global_and_local_single_pair_bind_unbind_are_exact() -> None:
    rng = np.random.default_rng(302)
    shape = SHAPES["4d"]
    raw_subject = rng.normal(size=np.prod(shape)) + 1j * rng.normal(size=np.prod(shape))
    raw_role = rng.normal(size=np.prod(shape)) + 1j * rng.normal(size=np.prod(shape))
    raw_value = rng.normal(size=np.prod(shape)) + 1j * rng.normal(size=np.prod(shape))
    for mode in ("global_fft", "local_butterfly"):
        subject = project(raw_subject, shape, mode)
        role = project(raw_role, shape, mode)
        value = project(raw_value, shape, mode)
        key = compose_key(subject, role, mode)
        memory = bind(key, value, mode)
        recovered = unbind(memory, key, mode)
        assert np.linalg.norm(recovered - value) / np.linalg.norm(value) < 2e-6


def test_projection_codes_have_unit_norm() -> None:
    rng = np.random.default_rng(303)
    raw = rng.normal(size=1024) + 1j * rng.normal(size=1024)
    for mode in ("global_fft", "local_butterfly"):
        code = project(raw, SHAPES["2d"], mode)
        assert code.dtype == np.complex64
        assert abs(np.linalg.norm(code) - 1.0) < 2e-6


def test_structured_open_set_abstention_and_feedback_pipeline_runs() -> None:
    result = run_one_case(304, "2d", SHAPES["2d"], "local_butterfly")
    assert result["fact_count"] == 80
    assert len(result["corruption_sweep"]) == 9
    assert 0.0 <= result["unique_holdout"]["top1_accuracy"] <= 1.0
    assert 0.0 <= result["unknown_holdout"]["false_accept_rate"] <= 1.0
    assert 0.0 <= result["contradiction_holdout"]["abstention_rate"] <= 1.0
    assert result["two_hop_feedback"]["chains"] == 32
    assert 0.0 <= result["two_hop_feedback"]["hop2_accuracy"] <= 1.0


if __name__ == "__main__":
    tests = [value for name, value in globals().copy().items()
             if name.startswith("test_") and callable(value)]
    for test in tests:
        test()
    print(f"{len(tests)} PIL-003 tests passed.")

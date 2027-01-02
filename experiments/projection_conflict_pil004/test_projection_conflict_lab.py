#!/usr/bin/env python3
from __future__ import annotations

import numpy as np

from projection_conflict_lab import (
    bind,
    compose_key,
    local_transform,
    local_transform_inverse,
    run_case,
    TOPOLOGIES,
    unbind,
    _unit_code,
)


def test_local_butterfly_is_unitary_for_2d_and_6d() -> None:
    rng = np.random.default_rng(401)
    for shape in ((16, 16), (4, 4, 4, 4, 4, 4)):
        field = rng.normal(size=shape) + 1j * rng.normal(size=shape)
        transformed = local_transform(field)
        recovered = local_transform_inverse(transformed)
        assert np.linalg.norm(recovered - field) / np.linalg.norm(field) < 1e-12
        assert abs(np.linalg.norm(transformed) - np.linalg.norm(field)) < 1e-10


def test_keyed_local_binding_round_trips_one_value() -> None:
    rng = np.random.default_rng(402)
    shape = (8, 8, 4, 4)
    subject = _unit_code(rng, shape)
    role = _unit_code(rng, shape)
    value = _unit_code(rng, shape)
    key = compose_key(subject, role)
    stored = bind(key, local_transform(value))
    recovered = unbind(stored, key)
    assert np.linalg.norm(recovered - value) / np.linalg.norm(value) < 2e-6



def test_2d_and_6d_layouts_have_equal_sample_counts_for_every_graph_size() -> None:
    for size in (128, 512, 2048):
        shape_2d = TOPOLOGIES["2d"][size]
        shape_6d = TOPOLOGIES["6d"][size]
        assert int(np.prod(shape_2d)) == int(np.prod(shape_6d)), (
            size, shape_2d, shape_6d
        )



def test_graph_case_reports_conflicts_partial_cues_and_novel_paths() -> None:
    result = run_case(403, 64, "2d", (16, 16))
    assert result["relation_count"] == 4
    assert result["conflict_subjects"] > 0
    assert len(result["partial_observation"]) == 3
    assert set(result["path_summary"]) == {"2", "3", "4"}
    assert result["multi_hop_paths"]
    assert result["conflict_channel"]["heldout_conflicts"] > 0
    assert 0.0 <= result["conflict_channel"]["conflict_detection_recall"] <= 1.0
    assert 0.0 <= result["unknown_queries"]["false_accept_rate"] <= 1.0


if __name__ == "__main__":
    tests = [value for name, value in globals().copy().items()
             if name.startswith("test_") and callable(value)]
    for test in tests:
        test()
    print(f"{len(tests)} PIL-004 tests passed.")

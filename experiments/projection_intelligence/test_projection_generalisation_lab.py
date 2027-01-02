#!/usr/bin/env python3
from __future__ import annotations

import numpy as np

from projection_block_lab import block_fft, block_ifft, block_phase_projection
from projection_generalisation_lab import (
    CALIBRATION_QUANTILES,
    _build_calibration,
    _fact_targets,
    _query_rows,
    _rank_candidates,
)
from projection_structure_lab import build_dataset, phase_code


def test_relation_dataset_has_single_and_contradictory_pairs() -> None:
    dataset = build_dataset(np.random.default_rng(9101), (8, 8))
    targets = _fact_targets(dataset)
    assert len(targets) == 32 * 4
    assert any(len(values) == 1 for values in targets.values())
    assert any(len(values) == 2 for values in targets.values())


def test_block_local_unbinding_ranks_exact_value_first() -> None:
    rng = np.random.default_rng(9102)
    shape, block = (8, 8), (4, 4)
    key = block_phase_projection(phase_code(rng, shape), block)
    value = phase_code(rng, shape)
    distractor = phase_code(rng, shape)
    candidates = np.asarray([value.ravel(), distractor.ravel()], dtype=np.complex128)
    trace = block_fft(key, block) * block_fft(value, block)
    first, second, score, margin = _rank_candidates(
        trace, key, candidates, block
    )
    recovered = block_ifft(
        trace * np.conj(block_fft(key, block)), shape, block
    )
    assert first == 0
    assert second == 1
    assert score > 0.999999
    assert margin > 0.9
    assert np.linalg.norm(recovered - value) < 1e-5


def test_calibration_thresholds_are_derived_from_training_graph() -> None:
    train = build_dataset(np.random.default_rng(9103), (8, 8))
    thresholds, memory = _build_calibration(train, "global", None)
    assert thresholds["calibration_clean_queries"] > 0
    assert set(thresholds["margin_floors"]) == {
        str(x) for x in CALIBRATION_QUANTILES
    }
    assert memory.shape == (8, 8)


def test_validation_query_set_contains_clean_conflict_and_missing_rows() -> None:
    train = build_dataset(np.random.default_rng(9104), (8, 8))
    thresholds, _ = _build_calibration(train, "global", None)
    validation = build_dataset(np.random.default_rng(9105), (8, 8))
    _validation_thresholds, validation_memory = _build_calibration(validation, "global", None)
    rows = _query_rows(validation, validation_memory, "global", None)
    assert rows["clean"]
    assert rows["contradictory"]
    assert rows["missing"]
    assert all(len(x["expected_targets"]) == 1 for x in rows["clean"])
    assert all(len(x["expected_targets"]) == 2 for x in rows["contradictory"])
    assert all(len(x["expected_targets"]) == 0 for x in rows["missing"])
    # Calibration was fitted on a different random graph.
    assert thresholds["score_floor_q05"] >= 0.0


if __name__ == "__main__":
    tests = [
        test_relation_dataset_has_single_and_contradictory_pairs,
        test_block_local_unbinding_ranks_exact_value_first,
        test_calibration_thresholds_are_derived_from_training_graph,
        test_validation_query_set_contains_clean_conflict_and_missing_rows,
    ]
    for test in tests:
        test()
    print(f"{len(tests)} PIL-009 generalisation tests passed.")

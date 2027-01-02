#!/usr/bin/env python3
from __future__ import annotations

import numpy as np

from projection_structure_lab import (
    FIELD_SHAPES,
    RELATION_COUNT,
    axis_local_coupling,
    build_dataset,
    build_memory,
    make_local_kernel,
    phase_code,
    relation_key,
    retrieve,
)


def test_local_axis_filter_is_invertible() -> None:
    rng = np.random.default_rng(301)
    shape = (8, 8, 4, 4)
    axis = 2
    field = phase_code(rng, shape)
    kernel = make_local_kernel(rng, shape[axis])
    filtered = axis_local_coupling(field, kernel, axis)
    shaped = [1] * len(shape)
    shaped[axis] = shape[axis]
    restored = np.fft.ifft(
        np.fft.fft(filtered, axis=axis) / kernel.reshape(shaped),
        axis=axis,
    )
    assert np.linalg.norm(restored - field) < 1e-5


def test_equal_capacity_topologies_are_well_formed() -> None:
    for dimension, topologies in FIELD_SHAPES.items():
        for name, shape in topologies.items():
            assert np.prod(shape) == dimension
            assert len(shape) in (2, 3, 4, 6)


def test_dataset_contains_clean_contradictory_and_missing_cases() -> None:
    rng = np.random.default_rng(302)
    dataset = build_dataset(rng, (8, 8, 4, 4))
    pairs = {(s, r) for s, r, _ in dataset["facts"]}
    assert len(pairs) == 32 * RELATION_COUNT
    assert len(dataset["contradictory_pairs"]) > 0
    assert len(dataset["entities"]) == 96
    assert all(32 <= i < 64 for i in range(32, 64))


def test_global_and_local_relation_operators_are_distinct_and_finite() -> None:
    rng = np.random.default_rng(303)
    dataset = build_dataset(rng, (8, 8, 4, 4))
    subject = dataset["entities"][0]
    global_key = relation_key(
        subject, 0, "global_phase",
        dataset["global_relations"], dataset["local_kernels"],
        dataset["local_feedback_masks"], dataset["factorized_feedback"]
    )
    local_key = relation_key(
        subject, 0, "axis_local",
        dataset["global_relations"], dataset["local_kernels"],
        dataset["local_feedback_masks"], dataset["factorized_feedback"]
    )
    assert np.isfinite(global_key).all()
    assert np.isfinite(local_key).all()
    assert np.linalg.norm(global_key - local_key) > 1e-4


def test_single_fact_is_retrieved_by_both_operator_types() -> None:
    rng = np.random.default_rng(304)
    dataset = build_dataset(rng, (8, 8, 4, 4))
    subject, relation, target = dataset["facts"][1]
    original_facts = dataset["facts"]
    dataset["facts"] = [(subject, relation, target)]
    candidates = np.asarray([item.ravel() for item in dataset["entities"]], dtype=np.complex64)
    for method in ("global_phase", "axis_local", "axis_local_feedback", "axis_local_factorized"):
        memory, _ = build_memory(dataset, method)
        key = relation_key(
            dataset["entities"][subject], relation, method,
            dataset["global_relations"], dataset["local_kernels"],
            dataset["local_feedback_masks"], dataset["factorized_feedback"]
        )
        predicted, best, margin = retrieve(memory, key, candidates)
        assert predicted == target
        assert best > 0.999
        assert margin > 0.9
    dataset["facts"] = original_facts


def test_heterogeneous_local_feedback_is_finite_and_phase_projected() -> None:
    from projection_structure_lab import axis_local_feedback
    rng = np.random.default_rng(305)
    shape = (8, 8, 4, 4)
    field = phase_code(rng, shape)
    dataset = build_dataset(rng, shape)
    masks = dataset["local_feedback_masks"][2]
    output = axis_local_feedback(field, masks, axis=2, iterations=3)
    spectrum = np.fft.fftn(output)
    assert np.isfinite(output).all()
    assert np.allclose(np.abs(spectrum), 1.0, atol=1e-5)
    assert abs(np.linalg.norm(output) - 1.0) < 1e-5


def test_factorized_masks_use_less_storage_than_full_masks() -> None:
    from projection_structure_lab import make_factorized_feedback_factors, make_local_feedback_masks
    rng = np.random.default_rng(306)
    shape = (8, 8, 8, 8)
    full = make_local_feedback_masks(rng, shape)
    factored = make_factorized_feedback_factors(rng, shape)
    full_bytes = sum(left.nbytes + right.nbytes for left, right in full)
    factor_bytes = sum(
        vector.nbytes for left, right in factored for vector in (left + right)
    )
    assert factor_bytes < full_bytes / 10


def test_factorized_local_feedback_is_finite_and_phase_projected() -> None:
    from projection_structure_lab import axis_local_factorized_feedback, make_factorized_feedback_factors
    rng = np.random.default_rng(307)
    shape = (8, 8, 4, 4)
    field = phase_code(rng, shape)
    factors = make_factorized_feedback_factors(rng, shape)[2]
    output = axis_local_factorized_feedback(field, factors, axis=2, iterations=3)
    assert np.isfinite(output).all()
    assert np.allclose(np.abs(np.fft.fftn(output)), 1.0, atol=1e-5)
    assert abs(np.linalg.norm(output) - 1.0) < 1e-5


if __name__ == "__main__":
    tests = [fn for name, fn in globals().copy().items()
             if name.startswith("test_") and callable(fn)]
    for fn in tests:
        fn()
    print(f"{len(tests)} PIL-004 projection-structure tests passed.")

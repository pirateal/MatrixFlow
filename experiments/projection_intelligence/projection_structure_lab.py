#!/usr/bin/env python3
"""PIL-003: structured local coupling, open-set recall and ambiguity tests.

All fields are numerical complex arrays on ordinary CPU hardware. The terms
"phase" and "field" describe a photonic-inspired mathematical representation,
not a physical optical processor.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

FIELD_SHAPES = {
    1024: {
        "2d": (32, 32),
        "3d": (8, 8, 16),
        "4d": (4, 4, 8, 8),
        "6d": (4, 4, 4, 4, 2, 2),
    },
    4096: {
        "2d": (64, 64),
        "3d": (16, 16, 16),
        "4d": (8, 8, 8, 8),
        "6d": (4, 4, 4, 4, 4, 4),
    },
}
METHODS = ("global_phase", "axis_local", "axis_local_feedback", "axis_local_factorized")
RELATION_COUNT = 4
ENTITY_COUNT = 64
DISTRACTOR_COUNT = 32
SUBJECT_COUNT = 32
NOISE_LEVELS = (0.0, 0.10, 0.25)


def phase_code(rng: np.random.Generator, shape: tuple[int, ...]) -> np.ndarray:
    spectrum = np.exp(1j * rng.uniform(-np.pi, np.pi, size=shape))
    return np.fft.ifftn(spectrum).astype(np.complex64)


def global_bind(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    return np.fft.ifftn(np.fft.fftn(left) * np.fft.fftn(right)).astype(np.complex64)


def make_local_kernel(rng: np.random.Generator, axis_length: int) -> np.ndarray:
    """Three-tap, invertible complex FIR kernel represented in the axis FFT domain."""
    taps = np.zeros(axis_length, dtype=np.complex128)
    taps[0] = 1.0
    taps[1 % axis_length] += 0.20 * np.exp(1j * rng.uniform(-np.pi, np.pi))
    taps[-1] += 0.12 * np.exp(1j * rng.uniform(-np.pi, np.pi))
    response = np.fft.fft(taps)
    if float(np.min(np.abs(response))) < 0.60:
        raise RuntimeError("local coupling kernel is insufficiently invertible")
    return response.astype(np.complex64)


def axis_local_coupling(field: np.ndarray, kernel_spectrum: np.ndarray,
                        axis: int) -> np.ndarray:
    """Couple each cell only to itself and its two neighbours along one axis."""
    if field.shape[axis] != kernel_spectrum.size:
        raise ValueError("local kernel length must match selected tensor axis")
    shape = [1] * field.ndim
    shape[axis] = kernel_spectrum.size
    spectrum = np.fft.fft(field, axis=axis)
    transformed = spectrum * kernel_spectrum.reshape(shape)
    return np.fft.ifft(transformed, axis=axis).astype(np.complex64)



def make_local_feedback_masks(rng: np.random.Generator,
                              shape: tuple[int, ...]) -> list[tuple[np.ndarray, np.ndarray]]:
    """Relation-specific, spatially heterogeneous neighbour coupling masks."""
    masks = []
    for _ in range(RELATION_COUNT):
        left = np.exp(1j * rng.uniform(-np.pi, np.pi, size=shape)).astype(np.complex64)
        right = np.exp(1j * rng.uniform(-np.pi, np.pi, size=shape)).astype(np.complex64)
        masks.append((left, right))
    return masks


def phase_projection(field: np.ndarray) -> np.ndarray:
    spectrum = np.fft.fftn(field)
    return np.fft.ifftn(np.exp(1j * np.angle(spectrum))).astype(np.complex64)


def axis_local_feedback(field: np.ndarray,
                        masks: tuple[np.ndarray, np.ndarray],
                        axis: int, iterations: int = 2) -> np.ndarray:
    """Iterate local neighbour coupling with a global phase-manifold projection.

    The mask coefficients vary by cell, while interaction remains restricted
    to the selected axis and its immediate neighbours. Each projection is a
    nonlinear feedback step that keeps the field on the unit-spectrum
    representation manifold.
    """
    left, right = masks
    state = field.astype(np.complex64, copy=True)
    for _ in range(iterations):
        neighbours = (
            0.42 * left * np.roll(state, 1, axis=axis)
            + 0.30 * right * np.roll(state, -1, axis=axis)
        )
        state = phase_projection(state + neighbours)
    return state



def make_factorized_feedback_factors(
    rng: np.random.Generator, shape: tuple[int, ...]
) -> list[tuple[list[np.ndarray], list[np.ndarray]]]:
    """Store heterogeneous local masks as products of per-axis phase vectors."""
    factors = []
    for _ in range(RELATION_COUNT):
        left = [
            np.exp(1j * rng.uniform(-np.pi, np.pi, size=axis_len)).astype(np.complex64)
            for axis_len in shape
        ]
        right = [
            np.exp(1j * rng.uniform(-np.pi, np.pi, size=axis_len)).astype(np.complex64)
            for axis_len in shape
        ]
        factors.append((left, right))
    return factors


def expand_factorized_mask(vectors: list[np.ndarray],
                           shape: tuple[int, ...]) -> np.ndarray:
    mask = np.ones(shape, dtype=np.complex64)
    for axis, vector in enumerate(vectors):
        view_shape = [1] * len(shape)
        view_shape[axis] = len(vector)
        mask *= vector.reshape(view_shape)
    return mask


def axis_local_factorized_feedback(
    field: np.ndarray,
    factors: tuple[list[np.ndarray], list[np.ndarray]],
    axis: int,
    iterations: int = 2,
) -> np.ndarray:
    """Local feedback using a rank-1 factorised complex mask per neighbour."""
    left_factors, right_factors = factors
    left_mask = expand_factorized_mask(left_factors, field.shape)
    right_mask = expand_factorized_mask(right_factors, field.shape)
    state = field.astype(np.complex64, copy=True)
    for _ in range(iterations):
        neighbours = (
            0.42 * left_mask * np.roll(state, 1, axis=axis)
            + 0.30 * right_mask * np.roll(state, -1, axis=axis)
        )
        state = phase_projection(state + neighbours)
    return state


def relation_key(subject: np.ndarray, relation_id: int, method: str,
                 global_relations: list[np.ndarray],
                 local_kernels: list[np.ndarray],
                 local_feedback_masks: list[tuple[np.ndarray, np.ndarray]],
                 factorized_feedback: list[tuple[list[np.ndarray], list[np.ndarray]]]) -> np.ndarray:
    if method == "global_phase":
        return global_bind(subject, global_relations[relation_id])
    if method == "axis_local":
        axis = relation_id % subject.ndim
        return axis_local_coupling(subject, local_kernels[relation_id], axis)
    if method == "axis_local_feedback":
        axis = relation_id % subject.ndim
        return axis_local_feedback(subject, local_feedback_masks[relation_id], axis)
    if method == "axis_local_factorized":
        axis = relation_id % subject.ndim
        return axis_local_factorized_feedback(subject, factorized_feedback[relation_id], axis)
    raise ValueError(f"unknown method: {method}")


def candidate_scores(recovered: np.ndarray, candidate_matrix: np.ndarray) -> np.ndarray:
    query = recovered.ravel().astype(np.complex64, copy=False)
    query_norm = float(np.linalg.norm(query)) + 1e-15
    candidate_norms = np.linalg.norm(candidate_matrix, axis=1) + 1e-15
    scores = np.abs(candidate_matrix.conj() @ query)
    return scores / (candidate_norms * query_norm)


def retrieve(memory_spectrum: np.ndarray, query_key: np.ndarray,
             candidate_matrix: np.ndarray) -> tuple[int, float, float]:
    key_spectrum = np.fft.fftn(query_key)
    magnitude = np.abs(key_spectrum)
    if float(np.min(magnitude)) < 1e-5:
        key_spectrum = key_spectrum + (1e-5 * np.exp(1j * np.angle(key_spectrum)))
    recovered = np.fft.ifftn(memory_spectrum / key_spectrum).astype(np.complex64)
    scores = candidate_scores(recovered, candidate_matrix)
    order = np.argsort(scores)
    best = int(order[-1])
    second = float(scores[order[-2]])
    return best, float(scores[best]), float(scores[best] - second)


def build_dataset(rng: np.random.Generator, shape: tuple[int, ...]) -> dict:
    entities = [phase_code(rng, shape) for _ in range(ENTITY_COUNT + DISTRACTOR_COUNT)]
    global_relations = [phase_code(rng, shape) for _ in range(RELATION_COUNT)]
    local_kernels = [
        make_local_kernel(rng, shape[relation_id % len(shape)])
        for relation_id in range(RELATION_COUNT)
    ]
    local_feedback_masks = make_local_feedback_masks(rng, shape)
    factorized_feedback = make_factorized_feedback_factors(rng, shape)

    facts: list[tuple[int, int, int]] = []
    contradictory_pairs: set[tuple[int, int]] = set()
    for subject_id in range(SUBJECT_COUNT):
        for relation_id in range(RELATION_COUNT):
            target_id = (subject_id * 7 + relation_id * 13 + 3) % ENTITY_COUNT
            facts.append((subject_id, relation_id, target_id))
            if (subject_id + 3 * relation_id) % 8 == 0:
                alternative = (target_id + 17 + relation_id) % ENTITY_COUNT
                facts.append((subject_id, relation_id, alternative))
                contradictory_pairs.add((subject_id, relation_id))

    return {
        "entities": entities,
        "global_relations": global_relations,
        "local_kernels": local_kernels,
        "local_feedback_masks": local_feedback_masks,
        "factorized_feedback": factorized_feedback,
        "facts": facts,
        "contradictory_pairs": contradictory_pairs,
    }


def build_memory(dataset: dict, method: str) -> tuple[np.ndarray, dict]:
    entities = dataset["entities"]
    shape = entities[0].shape
    memory_spectrum = np.zeros(shape, dtype=np.complex64)
    key_cache: dict[tuple[int, int], np.ndarray] = {}
    for subject_id, relation_id, target_id in dataset["facts"]:
        key = relation_key(
            entities[subject_id], relation_id, method,
            dataset["global_relations"], dataset["local_kernels"],
            dataset["local_feedback_masks"], dataset["factorized_feedback"]
        )
        key_cache[(subject_id, relation_id)] = key
        memory_spectrum += (
            np.fft.fftn(key) * np.fft.fftn(entities[target_id])
        ).astype(np.complex64)
    return memory_spectrum, key_cache


def evaluate_method(dataset: dict, method: str, rng: np.random.Generator) -> dict:
    entities = dataset["entities"]
    candidate_matrix = np.asarray([item.ravel() for item in entities], dtype=np.complex64)
    memory_spectrum, _ = build_memory(dataset, method)
    known_queries = []
    contradictory_queries = []
    unknown_queries = []

    for subject_id in range(SUBJECT_COUNT):
        for relation_id in range(RELATION_COUNT):
            expected = (subject_id * 7 + relation_id * 13 + 3) % ENTITY_COUNT
            query = (subject_id, relation_id, expected)
            if (subject_id, relation_id) in dataset["contradictory_pairs"]:
                contradictory_queries.append(query)
            else:
                known_queries.append(query)

    # These subjects exist in the vocabulary but have no stored relation for
    # any relation family. They model missing facts / open-set queries.
    for subject_id in range(SUBJECT_COUNT, ENTITY_COUNT):
        for relation_id in range(RELATION_COUNT):
            unknown_queries.append((subject_id, relation_id, None))

    def score_queries(queries: list[tuple[int, int, int | None]], sigma: float) -> list[dict]:
        output = []
        for subject_id, relation_id, expected in queries:
            subject = entities[subject_id]
            if sigma:
                noise = (
                    rng.normal(size=subject.shape)
                    + 1j * rng.normal(size=subject.shape)
                ).astype(np.complex64)
                query_subject = subject + (sigma / np.sqrt(2.0 * subject.size)) * noise
            else:
                query_subject = subject
            key = relation_key(
                query_subject.astype(np.complex64), relation_id, method,
                dataset["global_relations"], dataset["local_kernels"],
                dataset["local_feedback_masks"], dataset["factorized_feedback"]
            )
            predicted, best, margin = retrieve(memory_spectrum, key, candidate_matrix)
            output.append({
                "subject": subject_id,
                "relation": relation_id,
                "expected": expected,
                "predicted": predicted,
                "best_score": best,
                "margin": margin,
                "correct": None if expected is None else predicted == expected,
            })
        return output

    clean_known = score_queries(known_queries, 0.0)
    clean_contradictory = score_queries(contradictory_queries, 0.0)
    clean_unknown = score_queries(unknown_queries, 0.0)

    # Calibrate confidence floors on every other clean known query, then
    # measure abstention on held-out clean queries, contradictions and unknowns.
    calibration = clean_known[::2]
    heldout_clean = clean_known[1::2]
    score_floor = float(np.quantile([x["best_score"] for x in calibration], 0.05))
    margin_floor = float(np.quantile([x["margin"] for x in calibration], 0.05))

    def summarise(rows: list[dict]) -> dict:
        accepted = [x for x in rows if x["best_score"] >= score_floor and x["margin"] >= margin_floor]
        return {
            "queries": len(rows),
            "accepted": len(accepted),
            "abstained": len(rows) - len(accepted),
            "coverage": len(accepted) / max(len(rows), 1),
            "median_best_score": float(np.median([x["best_score"] for x in rows])) if rows else 0.0,
            "median_margin": float(np.median([x["margin"] for x in rows])) if rows else 0.0,
            "accepted_correct": sum(bool(x["correct"]) for x in accepted if x["correct"] is not None),
            "accepted_accuracy": (
                sum(bool(x["correct"]) for x in accepted if x["correct"] is not None)
                / max(sum(x["correct"] is not None for x in accepted), 1)
            ),
        }

    clean_eval = summarise(heldout_clean)
    clean_eval["correct_before_abstention"] = sum(bool(x["correct"]) for x in heldout_clean)
    clean_eval["accuracy_before_abstention"] = (
        clean_eval["correct_before_abstention"] / max(len(heldout_clean), 1)
    )
    contradictory_eval = summarise(clean_contradictory)
    contradictory_eval["ambiguous_rejection_rate"] = contradictory_eval["abstained"] / max(
        contradictory_eval["queries"], 1
    )
    unknown_eval = summarise(clean_unknown)
    unknown_eval["unknown_rejection_rate"] = unknown_eval["abstained"] / max(
        unknown_eval["queries"], 1
    )

    noise_results = []
    for sigma in (0.10, 0.25):
        noisy_known = score_queries(known_queries, sigma)
        noise_summary = summarise(noisy_known)
        noise_summary["noise_sigma"] = sigma
        noise_summary["accuracy_before_abstention"] = (
            sum(bool(x["correct"]) for x in noisy_known) / max(len(noisy_known), 1)
        )
        noise_results.append(noise_summary)

    return {
        "method": method,
        "association_field_bytes": int(memory_spectrum.nbytes),
        "entity_codebook_bytes": int(candidate_matrix.nbytes),
        "local_kernel_bytes": int(
            sum(x.nbytes for x in dataset["local_kernels"]) if method == "axis_local"
            else sum(left.nbytes + right.nbytes for left, right in dataset["local_feedback_masks"])
            if method == "axis_local_feedback"
            else sum(
                vector.nbytes
                for left, right in dataset["factorized_feedback"]
                for vector in (left + right)
            ) if method == "axis_local_factorized" else 0
        ),
        "fact_count": len(dataset["facts"]),
        "known_pair_count": len(known_queries),
        "contradictory_pair_count": len(contradictory_queries),
        "unknown_query_count": len(unknown_queries),
        "confidence_calibration": {
            "calibration_queries": len(calibration),
            "best_score_floor": score_floor,
            "margin_floor": margin_floor,
            "target_calibration_quantile": 0.05,
        },
        "clean_known_heldout": clean_eval,
        "contradictory_queries": contradictory_eval,
        "unknown_queries": unknown_eval,
        "noisy_known_queries": noise_results,
    }


def run_worker(shard_index: int, arch: str, output_dir: Path) -> dict:
    if shard_index not in (0, 1):
        raise ValueError("shard index must be 0 or 1")
    dimensions = (1024,) if shard_index == 0 else (4096,)
    seed = 20270130 + shard_index * 4001
    started = time.perf_counter()
    all_results = []
    for dimension in dimensions:
        for topology, shape in FIELD_SHAPES[dimension].items():
            for method in METHODS:
                rng = np.random.default_rng(seed + dimension + len(topology) * 37)
                dataset = build_dataset(rng, shape)
                query_rng = np.random.default_rng(seed + 100_000 + dimension + len(topology) * 37)
                result = evaluate_method(dataset, method, query_rng)
                result.update({
                    "dimension": dimension,
                    "topology": topology,
                    "shape": list(shape),
                    "tensor_rank": len(shape),
                })
                all_results.append(result)

    report = {
        "schema": "matrixflow-projection-structure-pil003-v1",
        "worker": {
            "arch": arch,
            "machine": platform.machine(),
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "shard_index": shard_index,
            "seed": seed,
            "cpu_only": True,
        },
        "methodology": {
            "global_phase": "global circular-convolution relation binding",
            "axis_local": "relation-specific invertible three-tap coupling along one tensor axis, followed by associative superposition",
            "axis_local_feedback": "two iterations of spatially heterogeneous nearest-neighbour coupling on one tensor axis, with phase-manifold projection after each iteration",
            "axis_local_factorized": "two iterations of axis-local neighbour coupling using rank-1 products of per-axis phase vectors, with phase-manifold projection after each iteration",
            "fact_types": [
                "single-target known relation",
                "equal-support contradictory relation",
                "missing relation for a known vocabulary entity",
                "noisy known relation query",
            ],
            "candidate_vocabulary": ENTITY_COUNT + DISTRACTOR_COUNT,
            "confidence_policy": "score and top-1/top-2 margin floors calibrated on alternating clean known queries",
            "not_physical_optics": True,
        },
        "results": all_results,
        "elapsed_seconds": time.perf_counter() - started,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"structure-{arch}-shard-{shard_index}.json"
    path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard-index", type=int, required=True)
    parser.add_argument("--arch", choices=("x86_64", "aarch64"), required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("structure-results"))
    args = parser.parse_args()
    run_worker(args.shard_index, args.arch, args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

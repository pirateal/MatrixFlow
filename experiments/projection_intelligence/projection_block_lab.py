#!/usr/bin/env python3
"""PIL-008: block-local binding, unbinding and phase-manifold projection."""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

from projection_structure_lab import (
    build_dataset,
    expand_factorized_mask,
    global_bind,
    phase_code,
    phase_projection,
)

SHAPES = {
    "2d": (64, 64),
    "4d": (8, 8, 8, 8),
}
BLOCK_SHAPES = {
    "2d": ((4, 4), (8, 8), (16, 16), (32, 32), (64, 64)),
    "4d": ((2, 2, 2, 2), (4, 4, 4, 4), (8, 8, 8, 8)),
}
ITERATIONS = 2


def _block_layout(shape: tuple[int, ...], block_shape: tuple[int, ...]):
    if len(shape) != len(block_shape):
        raise ValueError("block rank must equal field rank")
    if any(b < 1 or n % b for n, b in zip(shape, block_shape)):
        raise ValueError("every block dimension must divide the field dimension")
    grid_shape = tuple(n // b for n, b in zip(shape, block_shape))
    rank = len(shape)
    interleaved_shape = tuple(x for pair in zip(grid_shape, block_shape) for x in pair)
    permutation = tuple(range(0, 2 * rank, 2)) + tuple(range(1, 2 * rank, 2))
    inverse_permutation = tuple(int(x) for x in np.argsort(permutation))
    block_axes = tuple(range(rank, 2 * rank))
    return grid_shape, interleaved_shape, permutation, inverse_permutation, block_axes


def to_block_grid(field: np.ndarray, block_shape: tuple[int, ...]) -> np.ndarray:
    shape = tuple(int(x) for x in field.shape)
    _, interleaved_shape, permutation, _, _ = _block_layout(shape, block_shape)
    interleaved = np.asarray(field).reshape(interleaved_shape)
    return interleaved.transpose(permutation)


def from_block_grid(block_grid: np.ndarray, shape: tuple[int, ...],
                    block_shape: tuple[int, ...]) -> np.ndarray:
    _, _, _, inverse_permutation, _ = _block_layout(shape, block_shape)
    return block_grid.transpose(inverse_permutation).reshape(shape)


def block_fft(field: np.ndarray, block_shape: tuple[int, ...]) -> np.ndarray:
    block_grid = to_block_grid(field, block_shape)
    axes = tuple(range(len(block_shape), 2 * len(block_shape)))
    return np.fft.fftn(block_grid, axes=axes)


def block_ifft(block_spectrum: np.ndarray, shape: tuple[int, ...],
               block_shape: tuple[int, ...]) -> np.ndarray:
    axes = tuple(range(len(block_shape), 2 * len(block_shape)))
    block_grid = np.fft.ifftn(block_spectrum, axes=axes)
    return from_block_grid(block_grid, shape, block_shape)


def block_phase_projection(field: np.ndarray,
                            block_shape: tuple[int, ...]) -> np.ndarray:
    spectrum = block_fft(field, block_shape)
    projected = np.exp(1j * np.angle(spectrum))
    return block_ifft(projected, tuple(int(x) for x in field.shape), block_shape).astype(np.complex64)


def block_local_key(subject: np.ndarray, relation_id: int, dataset: dict,
                    block_shape: tuple[int, ...]) -> np.ndarray:
    state = np.asarray(subject, dtype=np.complex64).copy()
    left_vectors, right_vectors = dataset["factorized_feedback"][relation_id]
    left_mask = expand_factorized_mask(left_vectors, state.shape)
    right_mask = expand_factorized_mask(right_vectors, state.shape)
    axis = relation_id % state.ndim
    for _ in range(ITERATIONS):
        neighbours = (
            0.42 * left_mask * np.roll(state, 1, axis=axis)
            + 0.30 * right_mask * np.roll(state, -1, axis=axis)
        )
        state = block_phase_projection(state + neighbours, block_shape)
    return state


def global_local_key(subject: np.ndarray, relation_id: int, dataset: dict) -> np.ndarray:
    from projection_structure_lab import axis_local_factorized_feedback
    return axis_local_factorized_feedback(
        subject,
        dataset["factorized_feedback"][relation_id],
        relation_id % subject.ndim,
        iterations=ITERATIONS,
    )


def _candidate_scores(recovered: np.ndarray, candidates: np.ndarray) -> np.ndarray:
    query = recovered.ravel().astype(np.complex128, copy=False)
    qnorm = np.linalg.norm(query) + 1e-15
    norms = np.linalg.norm(candidates, axis=1) + 1e-15
    scores = np.abs(candidates.conj() @ query)
    return scores / (norms * qnorm)


def _build_memory(dataset: dict, block_shape: tuple[int, ...] | None) -> tuple[np.ndarray, dict]:
    shape = dataset["entities"][0].shape
    entities = dataset["entities"]
    memory_shape = shape if block_shape is None else to_block_grid(np.zeros(shape), block_shape).shape
    memory_spectrum = np.zeros(memory_shape, dtype=np.complex128)
    key_cache = {}
    for subject_id, relation_id, target_id in dataset["facts"]:
        cache_key = (subject_id, relation_id)
        if cache_key not in key_cache:
            key = (
                global_local_key(entities[subject_id], relation_id, dataset)
                if block_shape is None
                else block_local_key(entities[subject_id], relation_id, dataset, block_shape)
            )
            key_cache[cache_key] = key
        else:
            key = key_cache[cache_key]
        if block_shape is None:
            memory_spectrum += np.fft.fftn(key) * np.fft.fftn(entities[target_id])
        else:
            memory_spectrum += block_fft(key, block_shape) * block_fft(entities[target_id], block_shape)
    return memory_spectrum, key_cache


def _retrieve(memory_spectrum: np.ndarray, query_key: np.ndarray,
              candidates: np.ndarray, block_shape: tuple[int, ...] | None) -> tuple[int, float, float]:
    if block_shape is None:
        recovered = np.fft.ifftn(memory_spectrum * np.conj(np.fft.fftn(query_key)))
    else:
        cue_spectrum = block_fft(query_key, block_shape)
        recovered = block_ifft(
            memory_spectrum * np.conj(cue_spectrum),
            tuple(int(x) for x in query_key.shape),
            block_shape,
        )
    scores = _candidate_scores(recovered, candidates)
    order = np.argsort(scores)
    best = int(order[-1])
    return best, float(scores[best]), float(scores[order[-1]] - scores[order[-2]])


def _evaluate_queries(dataset: dict, method: str, block_shape: tuple[int, ...] | None,
                      rng: np.random.Generator, sigma: float = 0.0) -> list[dict]:
    entities = dataset["entities"]
    candidates = np.asarray([x.ravel() for x in entities], dtype=np.complex128)
    memory, _ = _build_memory(dataset, block_shape)
    contradictory = dataset["contradictory_pairs"]
    queries = []
    for subject_id in range(32):
        for relation_id in range(4):
            expected = (subject_id * 7 + relation_id * 13 + 3) % 64
            queries.append((subject_id, relation_id, expected))
    if sigma:
        query_rng = rng
    else:
        query_rng = None
    results = []
    for subject_id, relation_id, expected in queries:
        subject = entities[subject_id]
        if sigma:
            noise = (
                query_rng.normal(size=subject.shape)
                + 1j * query_rng.normal(size=subject.shape)
            ).astype(np.complex64)
            subject = subject + (sigma / np.sqrt(2.0 * subject.size)) * noise
        key = (
            global_local_key(subject, relation_id, dataset)
            if block_shape is None
            else block_local_key(subject, relation_id, dataset, block_shape)
        )
        predicted, score, margin = _retrieve(memory, key, candidates, block_shape)
        results.append({
            "subject": subject_id,
            "relation": relation_id,
            "expected": expected,
            "predicted": predicted,
            "best_score": score,
            "margin": margin,
            "correct": predicted == expected,
            "contradictory": (subject_id, relation_id) in contradictory,
        })
    return results


def _evaluate_missing(dataset: dict, block_shape: tuple[int, ...] | None) -> list[dict]:
    entities = dataset["entities"]
    candidates = np.asarray([x.ravel() for x in entities], dtype=np.complex128)
    memory, _ = _build_memory(dataset, block_shape)
    results = []
    for subject_id in range(32, 64):
        for relation_id in range(4):
            key = (
                global_local_key(entities[subject_id], relation_id, dataset)
                if block_shape is None
                else block_local_key(entities[subject_id], relation_id, dataset, block_shape)
            )
            predicted, score, margin = _retrieve(memory, key, candidates, block_shape)
            results.append({
                "subject": subject_id,
                "relation": relation_id,
                "predicted": predicted,
                "best_score": score,
                "margin": margin,
            })
    return results


def _summarise(rows: list[dict], score_floor: float, margin_floor: float,
               has_target: bool) -> dict:
    accepted = [x for x in rows if x["best_score"] >= score_floor and x["margin"] >= margin_floor]
    out = {
        "queries": len(rows),
        "accepted": len(accepted),
        "abstained": len(rows) - len(accepted),
        "coverage": len(accepted) / max(len(rows), 1),
        "median_best_score": float(np.median([x["best_score"] for x in rows])) if rows else 0.0,
        "median_margin": float(np.median([x["margin"] for x in rows])) if rows else 0.0,
    }
    if has_target:
        out["correct_before_abstention"] = sum(bool(x["correct"]) for x in rows)
        out["accuracy_before_abstention"] = out["correct_before_abstention"] / max(len(rows), 1)
        out["accepted_correct"] = sum(bool(x["correct"]) for x in accepted)
        out["accepted_accuracy"] = out["accepted_correct"] / max(len(accepted), 1)
    return out


def evaluate_configuration(dataset: dict, topology: str,
                           block_shape: tuple[int, ...] | None,
                           seed: int) -> dict:
    started = time.perf_counter()
    rng = np.random.default_rng(seed)
    known = _evaluate_queries(dataset, "global" if block_shape is None else "block",
                              block_shape, rng)
    known_rows = [x for x in known if not x["contradictory"]]
    contradictory_rows = [x for x in known if x["contradictory"]]
    calibration = known_rows[::2]
    held_clean = known_rows[1::2]
    score_floor = float(np.quantile([x["best_score"] for x in calibration], 0.05))
    margin_floor = float(np.quantile([x["margin"] for x in calibration], 0.05))
    missing = _evaluate_missing(dataset, block_shape)

    clean_summary = _summarise(held_clean, score_floor, margin_floor, True)
    contradictory_summary = _summarise(
        contradictory_rows, score_floor, margin_floor, True
    )
    missing_summary = _summarise(missing, score_floor, margin_floor, False)

    noisy = []
    for sigma in (0.10, 0.25):
        noisy_rows = _evaluate_queries(
            dataset, "global" if block_shape is None else "block",
            block_shape, np.random.default_rng(seed + int(sigma * 10000)), sigma
        )
        noisy_known = [x for x in noisy_rows if not x["contradictory"]]
        noisy_summary = _summarise(noisy_known, score_floor, margin_floor, True)
        noisy_summary["noise_sigma"] = sigma
        noisy.append(noisy_summary)

    return {
        "topology": topology,
        "block_shape": list(block_shape) if block_shape is not None else list(dataset["entities"][0].shape),
        "block_volume": int(np.prod(block_shape)) if block_shape is not None else int(np.prod(dataset["entities"][0].shape)),
        "is_global_control": block_shape is None,
        "fact_count": len(dataset["facts"]),
        "known_heldout": clean_summary,
        "contradictory": contradictory_summary,
        "missing": missing_summary,
        "calibration": {
            "queries": len(calibration),
            "score_floor": score_floor,
            "margin_floor": margin_floor,
            "quantile": 0.05,
        },
        "noisy_known": noisy,
        "elapsed_seconds": time.perf_counter() - started,
    }


def _projection_timing(field: np.ndarray, block_shape: tuple[int, ...] | None,
                       repeats: int = 5) -> float:
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        if block_shape is None:
            phase_projection(field)
        else:
            block_phase_projection(field, block_shape)
        times.append(time.perf_counter() - start)
    return float(np.median(times))


def run_worker(shard_index: int, arch: str, output_dir: Path) -> dict:
    if shard_index not in (0, 1):
        raise ValueError("shard_index must be 0 or 1")
    topology = "2d" if shard_index == 0 else "4d"
    shape = SHAPES[topology]
    seed = 20270208 + shard_index * 8009
    started = time.perf_counter()
    dataset = build_dataset(np.random.default_rng(seed), shape)
    results = []

    configurations = [(None, "global")]
    configurations.extend((block, "block") for block in BLOCK_SHAPES[topology])
    for block_shape, _kind in configurations:
        result = evaluate_configuration(
            dataset, topology, block_shape, seed + (0 if block_shape is None else int(np.prod(block_shape)))
        )
        field = dataset["entities"][0]
        result["projection_median_seconds"] = _projection_timing(field, block_shape)
        result["projection_ms_per_megapixel"] = (
            result["projection_median_seconds"] / (field.size / 1_000_000)
        )
        results.append(result)

    report = {
        "schema": "matrixflow-projection-block-local-pil008-v1",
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
            "global_control": "global circular-convolution binding/unbinding and global Fourier phase projection",
            "block_operator": "block-local circular-convolution binding/unbinding and independent Fourier phase projection per block",
            "feedback": "two passes of factorised nearest-neighbour coupling followed by the selected global or block-local phase projection",
            "candidate_vocabulary": 96,
            "fact_types": ["clean known", "contradictory", "missing relation", "noisy known"],
            "confidence_calibration": "score and top-1/top-2 margin floors from alternating clean known queries",
            "block_shapes": [list(x) for x, _ in configurations if x is not None],
            "not_physical_optics": True,
        },
        "results": results,
        "elapsed_seconds": time.perf_counter() - started,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"block-{arch}-shard-{shard_index}.json"
    path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard-index", type=int, required=True)
    parser.add_argument("--arch", choices=("x86_64", "aarch64"), required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("block-results"))
    args = parser.parse_args()
    run_worker(args.shard_index, args.arch, args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

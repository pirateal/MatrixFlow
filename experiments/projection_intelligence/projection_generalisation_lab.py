#!/usr/bin/env python3
"""PIL-009: independent-seed generalisation and contradiction-aware retrieval."""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

from projection_block_lab import (
    SHAPES,
    _build_memory,
    block_fft,
    block_ifft,
    block_local_key,
    global_local_key,
)
from projection_structure_lab import build_dataset

TOPOLOGIES = {
    "2d": {"shape": SHAPES["2d"], "block": (16, 16)},
    "4d": {"shape": SHAPES["4d"], "block": (4, 4, 4, 4)},
}
CALIBRATION_QUANTILES = (0.10, 0.25, 0.50)
VALIDATION_SEEDS = (202702091, 202702092, 202702093, 202702094)


def _rank_candidates(
    memory_spectrum: np.ndarray,
    query_key: np.ndarray,
    candidates: np.ndarray,
    block_shape: tuple[int, ...] | None,
) -> tuple[int, int, float, float]:
    if block_shape is None:
        recovered = np.fft.ifftn(memory_spectrum * np.conj(np.fft.fftn(query_key)))
    else:
        recovered = block_ifft(
            memory_spectrum * np.conj(block_fft(query_key, block_shape)),
            tuple(int(x) for x in query_key.shape),
            block_shape,
        )
    query = recovered.ravel().astype(np.complex128, copy=False)
    qnorm = float(np.linalg.norm(query)) + 1e-15
    cnorm = np.linalg.norm(candidates, axis=1) + 1e-15
    scores = np.abs(candidates.conj() @ query) / (cnorm * qnorm)
    top = np.argsort(scores)[-2:][::-1]
    return int(top[0]), int(top[1]), float(scores[top[0]]), float(scores[top[0]] - scores[top[1]])


def _relation_key(dataset: dict, subject_id: int, relation_id: int,
                  method: str, block_shape: tuple[int, ...] | None,
                  subject_override: np.ndarray | None = None) -> np.ndarray:
    subject = dataset["entities"][subject_id] if subject_override is None else subject_override
    if block_shape is None:
        return global_local_key(subject, relation_id, dataset)
    return block_local_key(subject, relation_id, dataset, block_shape)


def _fact_targets(dataset: dict) -> dict[tuple[int, int], list[int]]:
    targets: dict[tuple[int, int], list[int]] = {}
    for subject, relation, target in dataset["facts"]:
        targets.setdefault((subject, relation), []).append(target)
    return targets


def _build_calibration(dataset: dict, method: str,
                       block_shape: tuple[int, ...] | None) -> tuple[dict, dict]:
    candidates = np.asarray([x.ravel() for x in dataset["entities"]], dtype=np.complex128)
    memory, _ = _build_memory(dataset, block_shape)
    targets = _fact_targets(dataset)
    scores = []
    margins = []
    for subject_id in range(32):
        for relation_id in range(4):
            pair_targets = targets[(subject_id, relation_id)]
            if len(pair_targets) != 1:
                continue
            key = _relation_key(dataset, subject_id, relation_id, method, block_shape)
            _first, _second, score, margin = _rank_candidates(
                memory, key, candidates, block_shape
            )
            scores.append(score)
            margins.append(margin)
    thresholds = {
        "score_floor_q05": float(np.quantile(scores, 0.05)),
        "margin_floors": {
            str(q): float(np.quantile(margins, q))
            for q in CALIBRATION_QUANTILES
        },
        "calibration_clean_queries": len(scores),
    }
    return thresholds, memory


def _query_rows(dataset: dict, memory: np.ndarray, method: str,
                block_shape: tuple[int, ...] | None,
                noise_sigma: float = 0.0, seed: int = 0) -> dict:
    candidates = np.asarray([x.ravel() for x in dataset["entities"]], dtype=np.complex128)
    targets = _fact_targets(dataset)
    rng = np.random.default_rng(seed)
    clean = []
    contradictory = []
    missing = []
    noisy = []

    def run_query(subject_id: int, relation_id: int, expected_targets: list[int],
                  noisy_input: bool = False) -> dict:
        subject = dataset["entities"][subject_id]
        if noisy_input and noise_sigma > 0:
            noise = (
                rng.normal(size=subject.shape)
                + 1j * rng.normal(size=subject.shape)
            ).astype(np.complex64)
            subject = subject + (
                noise_sigma / np.sqrt(2.0 * subject.size)
            ) * noise
        key = _relation_key(
            dataset, subject_id, relation_id, method, block_shape,
            subject_override=np.asarray(subject, dtype=np.complex64),
        )
        first, second, score, margin = _rank_candidates(
            memory, key, candidates, block_shape
        )
        row = {
            "subject": subject_id,
            "relation": relation_id,
            "expected_targets": list(expected_targets),
            "top1": first,
            "top2": second,
            "best_score": score,
            "margin": margin,
            "correct_single": (first == expected_targets[0]) if len(expected_targets) == 1 else None,
            "both_conflict_targets_top2": (
                len(expected_targets) > 1
                and set(expected_targets).issubset({first, second})
            ),
        }
        return row

    for subject_id in range(32):
        for relation_id in range(4):
            expected_targets = targets[(subject_id, relation_id)]
            if len(expected_targets) > 1:
                contradictory.append(run_query(subject_id, relation_id, expected_targets))
            else:
                clean.append(run_query(subject_id, relation_id, expected_targets))
                if noise_sigma > 0:
                    noisy.append(run_query(
                        subject_id, relation_id, expected_targets, noisy_input=True
                    ))

    for subject_id in range(32, 64):
        for relation_id in range(4):
            missing.append(run_query(subject_id, relation_id, []))

    return {
        "clean": clean,
        "contradictory": contradictory,
        "missing": missing,
        "noisy": noisy,
    }


def _apply_threshold(rows: list[dict], score_floor: float,
                     margin_floor: float, category: str) -> dict:
    accepted = [
        row for row in rows
        if row["best_score"] >= score_floor and row["margin"] >= margin_floor
    ]
    out = {
        "queries": len(rows),
        "accepted": len(accepted),
        "abstained": len(rows) - len(accepted),
        "coverage": len(accepted) / max(len(rows), 1),
        "median_best_score": float(np.median([x["best_score"] for x in rows])) if rows else 0.0,
        "median_margin": float(np.median([x["margin"] for x in rows])) if rows else 0.0,
    }
    if category == "clean":
        out["correct_before_abstention"] = sum(bool(x["correct_single"]) for x in rows)
        out["accuracy_before_abstention"] = out["correct_before_abstention"] / max(len(rows), 1)
        out["accepted_correct"] = sum(bool(x["correct_single"]) for x in accepted)
        out["accepted_accuracy"] = out["accepted_correct"] / max(len(accepted), 1)
    elif category == "contradictory":
        out["both_targets_in_top2"] = sum(bool(x["both_conflict_targets_top2"]) for x in rows)
        out["both_targets_top2_rate"] = out["both_targets_in_top2"] / max(len(rows), 1)
    return out


def _summarise_seed(dataset: dict, method: str, block_shape: tuple[int, ...] | None,
                    thresholds: dict, seed: int) -> dict:
    build_start = time.perf_counter()
    data = _query_rows(dataset, *_build_calibration(dataset, method, block_shape)[1:],
                       method, block_shape)
    build_and_clean_seconds = time.perf_counter() - build_start
    clean_queries = data["clean"]
    contradictory_queries = data["contradictory"]
    missing_queries = data["missing"]
    noisy_queries = {}
    for sigma in (0.10, 0.25):
        noisy_data = _query_rows(
            dataset,
            _build_calibration(dataset, method, block_shape)[1],
            method,
            block_shape,
            noise_sigma=sigma,
            seed=seed + int(sigma * 10000),
        )
        noisy_queries[str(sigma)] = noisy_data["noisy"]

    thresholds_out = []
    for q, margin_floor in thresholds["margin_floors"].items():
        level = {
            "margin_quantile": float(q),
            "margin_floor": margin_floor,
            "clean": _apply_threshold(
                clean_queries, thresholds["score_floor_q05"], margin_floor, "clean"
            ),
            "contradictory": _apply_threshold(
                contradictory_queries, thresholds["score_floor_q05"], margin_floor, "contradictory"
            ),
            "missing": _apply_threshold(
                missing_queries, thresholds["score_floor_q05"], margin_floor, "missing"
            ),
            "noisy": {},
        }
        for sigma, rows in noisy_queries.items():
            noisy_summary = _apply_threshold(
                rows, thresholds["score_floor_q05"], margin_floor, "clean"
            )
            level["noisy"][sigma] = noisy_summary
        thresholds_out.append(level)

    return {
        "seed": seed,
        "known_clean_query_count": len(clean_queries),
        "contradictory_query_count": len(contradictory_queries),
        "missing_query_count": len(missing_queries),
        "cross_seed_calibration": thresholds,
        "threshold_results": thresholds_out,
        "both_conflict_targets_top2_rate": (
            sum(bool(x["both_conflict_targets_top2"]) for x in contradictory_queries)
            / max(len(contradictory_queries), 1)
        ),
        "build_and_clean_seconds": build_and_clean_seconds,
    }


def run_worker(shard_index: int, arch: str, output_dir: Path) -> dict:
    if shard_index not in (0, 1):
        raise ValueError("shard_index must be 0 or 1")
    topology = "2d" if shard_index == 0 else "4d"
    shape = TOPOLOGIES[topology]["shape"]
    block_shape = TOPOLOGIES[topology]["block"]
    calibration_seed = 202702095 + shard_index * 9001
    started = time.perf_counter()

    results = []
    for method, block in (("global", None), ("block_local", block_shape)):
        train_dataset = build_dataset(np.random.default_rng(calibration_seed), shape)
        threshold_start = time.perf_counter()
        thresholds, _train_memory = _build_calibration(train_dataset, method, block)
        calibration_seconds = time.perf_counter() - threshold_start
        seed_results = []
        for seed in VALIDATION_SEEDS:
            validation_dataset = build_dataset(np.random.default_rng(seed + shard_index * 100), shape)
            seed_results.append(
                _summarise_seed(validation_dataset, method, block, thresholds, seed + shard_index * 100)
            )
        results.append({
            "topology": topology,
            "field_shape": list(shape),
            "field_samples": int(np.prod(shape)),
            "method": method,
            "block_shape": list(block) if block is not None else list(shape),
            "block_volume": int(np.prod(block)) if block is not None else int(np.prod(shape)),
            "calibration_seed": calibration_seed,
            "calibration_thresholds": thresholds,
            "calibration_seconds": calibration_seconds,
            "validation_seeds": seed_results,
        })

    report = {
        "schema": "matrixflow-projection-generalisation-pil009-v1",
        "worker": {
            "arch": arch,
            "machine": platform.machine(),
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "shard_index": shard_index,
            "calibration_seed": calibration_seed,
            "validation_seeds": list(VALIDATION_SEEDS),
            "cpu_only": True,
        },
        "methodology": {
            "calibration": "one independent random relation graph; q05 score floor and q10/q25/q50 margin floors estimated from single-target known pairs",
            "validation": "four independent random relation graphs not used in calibration",
            "contradiction_detection": "measure whether both known target entities appear in the top-two retrieved candidate list",
            "abstention": "score and margin thresholds calibrated once, then held fixed across validation seeds",
            "candidate_vocabulary": 96,
            "not_physical_optics": True,
        },
        "results": results,
        "elapsed_seconds": time.perf_counter() - started,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"generalisation-{arch}-shard-{shard_index}.json"
    path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard-index", type=int, required=True)
    parser.add_argument("--arch", choices=("x86_64", "aarch64"), required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("generalisation-results"))
    args = parser.parse_args()
    run_worker(args.shard_index, args.arch, args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

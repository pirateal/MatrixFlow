#!/usr/bin/env python3
"""PIL-004: conflict-aware projection memory and multi-hop graph composition.

CPU numerical experiment. This is not a photonic device simulator.
"""
from __future__ import annotations

import argparse
import json
import math
import platform
import sys
import time
from pathlib import Path

import numpy as np

GRAPH_SIZES = (128, 512, 2048)
RELATIONS = 4
PATH_LENGTHS = (2, 3, 4)
TOPOLOGIES = {
    "2d": {
        128: (64, 64),
        512: (64, 128),
        2048: (128, 128),
    },
    "6d": {
        128: (4, 4, 4, 4, 4, 4),
        512: (8, 8, 4, 4, 2, 2),
        2048: (8, 8, 4, 4, 4, 4),
    },
}


def _unit_code(rng: np.random.Generator, shape: tuple[int, ...]) -> np.ndarray:
    d = int(np.prod(shape))
    phase = rng.uniform(-np.pi, np.pi, size=d).astype(np.float32)
    return (np.exp(1j * phase).astype(np.complex64) / np.sqrt(d)).reshape(shape)


def _axis_mix(field: np.ndarray, axis: int, inverse: bool) -> np.ndarray:
    n = field.shape[axis]
    if n % 2:
        raise ValueError("all local-butterfly axes must have even dimensions")
    even = [slice(None)] * field.ndim
    odd = [slice(None)] * field.ndim
    even[axis], odd[axis] = slice(0, n, 2), slice(1, n, 2)
    even, odd = tuple(even), tuple(odd)
    a, b = field[even], field[odd]
    phase = np.exp(1j * (axis + 1) * 0.271)
    if inverse:
        first = (a + b) / np.sqrt(2.0)
        second = np.conj(phase) * (a - b) / np.sqrt(2.0)
    else:
        first = (a + phase * b) / np.sqrt(2.0)
        second = (a - phase * b) / np.sqrt(2.0)
    result = np.empty_like(field)
    result[even], result[odd] = first, second
    return result


def local_transform(field: np.ndarray) -> np.ndarray:
    result = np.asarray(field, dtype=np.complex128)
    for axis in range(result.ndim):
        result = _axis_mix(result, axis, inverse=False)
    return result


def local_transform_inverse(field: np.ndarray) -> np.ndarray:
    result = np.asarray(field, dtype=np.complex128)
    for axis in reversed(range(result.ndim)):
        result = _axis_mix(result, axis, inverse=True)
    return result


def compose_key(subject: np.ndarray, role: np.ndarray) -> np.ndarray:
    if subject.shape != role.shape:
        raise ValueError("subject and relation role must have the same shape")
    d = subject.size
    return (np.sqrt(d) * subject * role).astype(np.complex64)


def bind(key: np.ndarray, value_transformed: np.ndarray) -> np.ndarray:
    d = key.size
    return (np.sqrt(d) * key * value_transformed).astype(np.complex64)


def unbind(memory: np.ndarray, key: np.ndarray) -> np.ndarray:
    d = key.size
    intermediate = memory * np.conj(np.sqrt(d) * key)
    return local_transform_inverse(intermediate).astype(np.complex64)


def candidate_scores(query: np.ndarray, candidates: np.ndarray,
                     candidate_conjugates: np.ndarray | None = None) -> np.ndarray:
    q = np.asarray(query, dtype=np.complex64).ravel()
    matrix = (np.asarray(candidates, dtype=np.complex64).conj()
              if candidate_conjugates is None else candidate_conjugates)
    scores = np.abs(matrix @ q)
    return (scores / (np.linalg.norm(q) + 1e-15)).astype(np.float64)


def decode(memory: np.ndarray, subject: np.ndarray, role: np.ndarray,
           candidates: np.ndarray,
           candidate_conjugates: np.ndarray | None = None) -> tuple[int, float, float]:
    key = compose_key(subject.reshape(role.shape), role)
    recovered = unbind(memory, key)
    scores = candidate_scores(recovered, candidates, candidate_conjugates)
    order = np.argpartition(scores, -2)[-2:]
    order = order[np.argsort(scores[order])]
    best, second = int(order[-1]), int(order[-2])
    return best, float(scores[best]), float(scores[best] - scores[second])


def calibrate_score_margin(
    known: list[tuple[float, float]],
    unknown: list[tuple[float, float]],
) -> dict:
    """Choose score/margin thresholds using a calibration-only balanced accuracy."""
    best = (-1.0, 0.0, 0.0, 0.0, 0.0)
    if not known or not unknown:
        raise ValueError("known and unknown calibration sets must be nonempty")
    score_values = np.linspace(
        min(x[0] for x in known + unknown),
        max(x[0] for x in known + unknown), 41
    )
    margin_values = np.linspace(
        min(x[1] for x in known + unknown),
        max(x[1] for x in known + unknown), 31
    )
    for score_threshold in score_values:
        for margin_threshold in margin_values:
            known_accept = sum(
                s >= score_threshold and m >= margin_threshold for s, m in known
            ) / len(known)
            unknown_reject = sum(
                not (s >= score_threshold and m >= margin_threshold) for s, m in unknown
            ) / len(unknown)
            balanced = 0.5 * (known_accept + unknown_reject)
            candidate = (balanced, score_threshold, margin_threshold,
                         known_accept, unknown_reject)
            if candidate[0] > best[0] + 1e-12 or (
                abs(candidate[0] - best[0]) <= 1e-12
                and (candidate[1], candidate[2]) > (best[1], best[2])
            ):
                best = candidate
    return {
        "score_threshold": float(best[1]),
        "margin_threshold": float(best[2]),
        "balanced_accuracy": float(best[0]),
        "known_acceptance": float(best[3]),
        "unknown_rejection": float(best[4]),
    }


def calibrate_conflict_threshold(
    conflict_scores: list[float], clean_scores: list[float]
) -> dict:
    best = (-1.0, 0.0, 0.0, 0.0)
    all_scores = conflict_scores + clean_scores
    for threshold in np.linspace(min(all_scores), max(all_scores), 61):
        recall = sum(x >= threshold for x in conflict_scores) / len(conflict_scores)
        specificity = sum(x < threshold for x in clean_scores) / len(clean_scores)
        balanced = 0.5 * (recall + specificity)
        candidate = (balanced, float(threshold), recall, specificity)
        if candidate[0] > best[0] + 1e-12:
            best = candidate
    return {
        "threshold": best[1],
        "balanced_accuracy": best[0],
        "conflict_recall": best[2],
        "clean_specificity": best[3],
    }


def run_case(seed: int, size: int, topology: str, shape: tuple[int, ...]) -> dict:
    rng = np.random.default_rng(seed + size * 17 + len(shape) * 131)
    started = time.perf_counter()
    d = int(np.prod(shape))
    if d < size * 2:
        raise ValueError("field size must be at least twice the graph size for this test")

    phase = rng.uniform(-np.pi, np.pi, size=(size, d)).astype(np.float32)
    entities = (np.exp(1j * phase).astype(np.complex64) / np.sqrt(d))
    roles = np.asarray([_unit_code(rng, shape) for _ in range(RELATIONS)])
    entity_conjugates = entities.conj()

    # Each relation is a permutation over nodes. A path's composite mapping is
    # never stored; the final target is obtained only by iterative edge retrieval.
    maps = np.asarray([rng.permutation(size) for _ in range(RELATIONS)], dtype=np.int32)
    relation_subjects: list[set[int]] = [set() for _ in range(RELATIONS)]
    paths: list[dict] = []
    chain_count = 5 if size == 128 else (8 if size == 512 else 10)
    for length in PATH_LENGTHS:
        for _ in range(chain_count):
            start_node = int(rng.integers(size))
            relation_sequence = tuple(int(x) for x in rng.integers(RELATIONS, size=length))
            node = start_node
            expected_nodes = [node]
            for rel in relation_sequence:
                relation_subjects[rel].add(node)
                node = int(maps[rel, node])
                expected_nodes.append(node)
            paths.append({
                "start": start_node,
                "relations": relation_sequence,
                "expected_nodes": tuple(expected_nodes),
            })

    # Conflict subjects never overlap path subjects, so the graph-path test
    # evaluates unambiguous edges. Each conflict stores two different values.
    conflict_ids: list[np.ndarray] = []
    alternative_targets: list[dict[int, int]] = []
    for rel in range(RELATIONS):
        available = np.asarray(
            [i for i in range(size) if i not in relation_subjects[rel]], dtype=np.int32
        )
        conflict_count = min(max(8, size // 12), max(4, len(available) // 3))
        selected = rng.choice(available, size=conflict_count, replace=False)
        conflict_ids.append(np.asarray(selected, dtype=np.int32))
        alt_map: dict[int, int] = {}
        for subject_id in selected:
            candidate = int(rng.integers(size - 1))
            if candidate >= int(maps[rel, subject_id]):
                candidate += 1
            alt_map[int(subject_id)] = candidate
        alternative_targets.append(alt_map)

    # A separate phase-coded marker lets the memory express "this key has
    # competing values" instead of forcing the normal value trace to decide.
    transformed_entities = np.empty_like(entities)
    for i in range(size):
        transformed_entities[i] = local_transform(entities[i].reshape(shape)).ravel().astype(np.complex64)
    marker = _unit_code(rng, shape)
    transformed_marker = local_transform(marker.reshape(shape)).astype(np.complex64)

    memories = np.zeros((RELATIONS,) + shape, dtype=np.complex64)
    conflict_memories = np.zeros((RELATIONS,) + shape, dtype=np.complex64)
    for rel in range(RELATIONS):
        role = roles[rel]
        conflict_set = alternative_targets[rel]
        for subject_id in range(size):
            key = compose_key(entities[subject_id].reshape(shape), role)
            memories[rel] += bind(
                key, transformed_entities[int(maps[rel, subject_id])].reshape(shape)
            )
            if subject_id in conflict_set:
                memories[rel] += bind(
                    key, transformed_entities[conflict_set[subject_id]].reshape(shape)
                )
                conflict_memories[rel] += bind(key, transformed_marker)

    # Split conflict subjects into calibration and held-out subsets.
    conflict_cal: list[tuple[int, int]] = []
    conflict_eval: list[tuple[int, int]] = []
    clean_cal: list[tuple[int, int]] = []
    clean_eval: list[tuple[int, int]] = []
    for rel in range(RELATIONS):
        cids = conflict_ids[rel].copy()
        rng.shuffle(cids)
        split = max(1, len(cids) // 2)
        conflict_cal.extend((rel, int(x)) for x in cids[:split])
        conflict_eval.extend((rel, int(x)) for x in cids[split:])
        clean_candidates = np.asarray([
            i for i in range(size)
            if i not in alternative_targets[rel] and i not in relation_subjects[rel]
        ], dtype=np.int32)
        rng.shuffle(clean_candidates)
        clean_cal.extend((rel, int(x)) for x in clean_candidates[:split])
        clean_eval.extend((rel, int(x)) for x in clean_candidates[split:2 * split])

    def conflict_score(rel: int, subject: np.ndarray) -> float:
        key = compose_key(subject.reshape(shape), roles[rel])
        recovered = unbind(conflict_memories[rel], key)
        return float(abs(np.vdot(marker.ravel(), recovered.ravel())) /
                     ((np.linalg.norm(marker) * np.linalg.norm(recovered)) + 1e-15))

    conflict_cal_scores = [conflict_score(r, entities[i]) for r, i in conflict_cal]
    clean_cal_scores = [conflict_score(r, entities[i]) for r, i in clean_cal]
    conflict_threshold = calibrate_conflict_threshold(conflict_cal_scores, clean_cal_scores)

    # Calibrate an open-set rejection threshold on clean known subjects versus
    # independently generated subjects that do not belong to this graph.
    known_cal: list[tuple[float, float]] = []
    unknown_cal: list[tuple[float, float]] = []
    known_eval: list[tuple[int, int]] = []
    for rel in range(RELATIONS):
        available = [
            i for i in range(size)
            if i not in alternative_targets[rel] and i not in relation_subjects[rel]
        ]
        rng.shuffle(available)
        cut = max(2, min(12, len(available) // 4))
        known_cal.extend(decode(memories[rel], entities[i], roles[rel], entities, entity_conjugates)[1:]
                          for i in available[:cut])
        known_eval.extend((rel, int(i)) for i in available[cut:cut + cut])
        for _ in range(cut):
            unknown = _unit_code(rng, shape).ravel()
            unknown_cal.append(decode(
                memories[rel], unknown, roles[rel], entities, entity_conjugates
            )[1:])

    open_threshold = calibrate_score_margin(known_cal, unknown_cal)

    known_results = []
    for rel, subject_id in known_eval:
        pred, score, margin = decode(
            memories[rel], entities[subject_id], roles[rel], entities, entity_conjugates
        )
        accepted = (score >= open_threshold["score_threshold"]
                    and margin >= open_threshold["margin_threshold"])
        known_results.append({
            "correct": pred == int(maps[rel, subject_id]),
            "accepted": accepted,
            "score": score,
            "margin": margin,
        })

    unknown_results = []
    for rel in range(RELATIONS):
        for _ in range(12):
            unknown = _unit_code(rng, shape).ravel()
            _, score, margin = decode(
                memories[rel], unknown, roles[rel], entities, entity_conjugates
            )
            accepted = (score >= open_threshold["score_threshold"]
                        and margin >= open_threshold["margin_threshold"])
            unknown_results.append({"accepted": accepted, "score": score, "margin": margin})

    conflict_results = []
    for rel, subject_id in conflict_eval:
        marker_score = conflict_score(rel, entities[subject_id])
        detected = marker_score >= conflict_threshold["threshold"]
        pred, score, margin = decode(
            memories[rel], entities[subject_id], roles[rel].reshape(shape), entities
        )
        allowed = {
            int(maps[rel, subject_id]),
            int(alternative_targets[rel][subject_id]),
        }
        conflict_results.append({
            "detected": detected,
            "candidate_is_one_of_alternatives": pred in allowed,
            "score": score,
            "margin": margin,
            "marker_score": marker_score,
        })

    clean_conflict_results = []
    for rel, subject_id in clean_eval:
        marker_score = conflict_score(rel, entities[subject_id])
        clean_conflict_results.append({
            "detected": marker_score >= conflict_threshold["threshold"],
            "marker_score": marker_score,
        })

    # Partial observation: erase 25% or 50% of subject phase coordinates.
    # This tests graceful retrieval under missing coordinates, not magical
    # recovery of arbitrary missing source data.
    partial_results = []
    partial_subjects = known_eval[:min(24, len(known_eval))]
    for dropout in (0.0, 0.25, 0.50):
        records = []
        for rel, subject_id in partial_subjects:
            query = entities[subject_id].copy()
            if dropout:
                keep = rng.random(d) >= dropout
                query *= keep.astype(np.float32)
                query /= np.sqrt(max(float(keep.mean()), 1.0 / d))
            pred, score, margin = decode(
                memories[rel], query, roles[rel], entities, entity_conjugates
            )
            accepted = (score >= open_threshold["score_threshold"]
                        and margin >= open_threshold["margin_threshold"])
            records.append({
                "correct": pred == int(maps[rel, subject_id]),
                "accepted": accepted,
            })
        accepted = [x for x in records if x["accepted"]]
        partial_results.append({
            "dropout_fraction": dropout,
            "queries": len(records),
            "correct_hits": sum(int(x["correct"]) for x in records),
            "accepted_count": len(accepted),
            "accepted_correct_hits": sum(int(x["correct"]) for x in accepted),
            "top1_accuracy": sum(int(x["correct"]) for x in records) / max(len(records), 1),
            "coverage": len(accepted) / max(len(records), 1),
            "selective_accuracy": (
                sum(int(x["correct"]) for x in accepted) / len(accepted)
                if accepted else 0.0
            ),
        })

    # Multi-hop path composition. The composite path relation is absent from
    # memory: each transition is retrieved, and its decoded node becomes the
    # next transition's subject.
    path_results = []
    for path in paths:
        current = path["start"]
        decoded_nodes = [current]
        for rel in path["relations"]:
            current, _, _ = decode(
                memories[rel], entities[current], roles[rel], entities, entity_conjugates
            )
            decoded_nodes.append(current)
        expected = path["expected_nodes"]
        hit_by_hop = [decoded_nodes[i + 1] == expected[i + 1]
                      for i in range(len(path["relations"]))]
        path_results.append({
            "length": len(path["relations"]),
            "correct_hops": sum(hit_by_hop),
            "total_hops": len(hit_by_hop),
            "exact_path": all(hit_by_hop),
            "decoded_target": decoded_nodes[-1],
            "expected_target": expected[-1],
        })

    def avg_rate(values: list[bool]) -> float:
        return sum(int(x) for x in values) / max(len(values), 1)

    conflict_detected = [x["detected"] for x in conflict_results]
    clean_detected = [x["detected"] for x in clean_conflict_results]
    return {
        "graph_size": size,
        "topology": topology,
        "shape": list(shape),
        "dimension": d,
        "relation_count": RELATIONS,
        "stored_edge_count": size * RELATIONS + sum(len(x) for x in conflict_ids),
        "conflict_subjects": sum(len(x) for x in conflict_ids),
        "association_bytes": int(memories.nbytes),
        "conflict_channel_bytes": int(conflict_memories.nbytes),
        "entity_codebook_bytes": int(entities.nbytes),
        "unique_known": {
            "queries": len(known_results),
            "correct_hits": sum(int(x["correct"]) for x in known_results),
            "accepted_count": sum(int(x["accepted"]) for x in known_results),
            "top1_accuracy": avg_rate([x["correct"] for x in known_results]),
            "coverage": avg_rate([x["accepted"] for x in known_results]),
            "selective_accuracy": (
                avg_rate([x["correct"] for x in known_results if x["accepted"]])
                if any(x["accepted"] for x in known_results) else 0.0
            ),
        },
        "unknown_queries": {
            "queries": len(unknown_results),
            "false_accepts": sum(int(x["accepted"]) for x in unknown_results),
            "false_accept_rate": avg_rate([x["accepted"] for x in unknown_results]),
        },
        "conflict_channel": {
            "heldout_conflicts": len(conflict_results),
            "conflict_detection_hits": sum(int(x) for x in conflict_detected),
            "conflict_detection_recall": avg_rate(conflict_detected),
            "clean_controls": len(clean_conflict_results),
            "clean_false_alarms": sum(int(x) for x in clean_detected),
            "clean_false_alarm_rate": avg_rate(clean_detected),
            "balanced_accuracy": 0.5 * (
                avg_rate(conflict_detected) + 1.0 - avg_rate(clean_detected)
            ),
            "candidate_within_conflict_alternatives": avg_rate([
                x["candidate_is_one_of_alternatives"] for x in conflict_results
            ]),
            "threshold": conflict_threshold,
        },
        "open_set_calibration": open_threshold,
        "partial_observation": partial_results,
        "multi_hop_paths": path_results,
        "path_summary": {
            str(length): {
                "queries": sum(x["length"] == length for x in path_results),
                "exact_paths": sum(x["exact_path"] for x in path_results if x["length"] == length),
                "correct_hops": sum(x["correct_hops"] for x in path_results if x["length"] == length),
                "total_hops": sum(x["total_hops"] for x in path_results if x["length"] == length),
                "exact_path_accuracy": avg_rate([
                    x["exact_path"] for x in path_results if x["length"] == length
                ]),
                "hop_accuracy": (
                    sum(x["correct_hops"] for x in path_results if x["length"] == length) /
                    max(sum(x["total_hops"] for x in path_results if x["length"] == length), 1)
                ),
            } for length in PATH_LENGTHS
        },
        "elapsed_seconds": time.perf_counter() - started,
    }


def run_worker(shard_index: int, arch: str, output_dir: Path) -> dict:
    if shard_index not in (0, 1):
        raise ValueError("shard_index must be 0 or 1")
    sizes = (128, 512) if shard_index == 0 else (2048,)
    seed = 20270204 + shard_index * 4001
    started = time.perf_counter()
    cases = []
    for size in sizes:
        for topology, layouts in TOPOLOGIES.items():
            cases.append(run_case(seed, size, topology, layouts[size]))
    report = {
        "schema": "matrixflow-projection-conflict-pil004-v1",
        "worker": {
            "arch": arch,
            "machine": platform.machine(),
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "shard_index": shard_index,
            "seed": seed,
            "cpu_only": True,
        },
        "method": {
            "relation_memory": "one local-butterfly superposition field per relation",
            "conflict_memory": "separate phase-coded marker channel for keys with competing values",
            "unknown_handling": "score and top-two-margin thresholds calibrated on disjoint known and unknown queries",
            "path_reasoning": "2/3/4-hop paths composed by repeated retrieval; no composite path edges stored",
            "partial_observation": "random coordinate erasure of subject phase code",
            "not_physical_optics": True,
        },
        "cases": cases,
        "elapsed_seconds": time.perf_counter() - started,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"pil004-{arch}-shard-{shard_index}.json"
    path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard-index", type=int, required=True)
    parser.add_argument("--arch", choices=("x86_64", "aarch64"), required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("pil004-results"))
    args = parser.parse_args()
    run_worker(args.shard_index, args.arch, args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

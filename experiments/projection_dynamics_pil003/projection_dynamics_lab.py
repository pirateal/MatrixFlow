#!/usr/bin/env python3
"""PIL-003: structured local/global projections, uncertainty and feedback."""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

DIMENSION = 1024
SHAPES = {
    "2d": (32, 32),
    "3d": (16, 8, 8),
    "4d": (8, 8, 4, 4),
    "6d": (4, 4, 4, 4, 2, 2),
}
MODES = ("global_fft", "local_butterfly")
CORRUPTIONS = ((0.0, 0.0), (0.25, 0.0), (0.50, 0.0),
               (0.0, 0.25), (0.0, 0.50), (0.25, 0.25),
               (0.50, 0.25), (0.25, 0.50), (0.50, 0.50))


def project(raw: np.ndarray, shape: tuple[int, ...], mode: str) -> np.ndarray:
    """Map a structured complex feature field to a unit-norm phase code."""
    field = np.asarray(raw, dtype=np.complex128).reshape(shape)
    d = field.size
    if mode == "global_fft":
        spectrum = np.fft.fftn(field)
        code = np.fft.ifftn(np.exp(1j * np.angle(spectrum)))
    elif mode == "local_butterfly":
        code = np.exp(1j * np.angle(field)) / np.sqrt(d)
    else:
        raise ValueError(f"unknown projection mode: {mode}")
    return np.asarray(code, dtype=np.complex64)


def _axis_mix(field: np.ndarray, axis: int, inverse: bool) -> np.ndarray:
    """Unitary pairwise nearest-neighbour butterfly along one tensor axis."""
    n = field.shape[axis]
    if n % 2:
        raise ValueError("local butterfly requires even axis sizes")
    even_index = [slice(None)] * field.ndim
    odd_index = [slice(None)] * field.ndim
    even_index[axis] = slice(0, n, 2)
    odd_index[axis] = slice(1, n, 2)
    even_index_t, odd_index_t = tuple(even_index), tuple(odd_index)
    a, b = field[even_index_t], field[odd_index_t]
    phase = np.exp(1j * (axis + 1) * 0.271)
    if inverse:
        first = (a + b) / np.sqrt(2.0)
        second = np.conj(phase) * (a - b) / np.sqrt(2.0)
    else:
        first = (a + phase * b) / np.sqrt(2.0)
        second = (a - phase * b) / np.sqrt(2.0)
    out = np.empty_like(field)
    out[even_index_t] = first
    out[odd_index_t] = second
    return out


def local_transform(field: np.ndarray) -> np.ndarray:
    out = np.asarray(field, dtype=np.complex128)
    for axis in range(out.ndim):
        out = _axis_mix(out, axis, inverse=False)
    return out


def local_transform_inverse(field: np.ndarray) -> np.ndarray:
    out = np.asarray(field, dtype=np.complex128)
    for axis in reversed(range(out.ndim)):
        out = _axis_mix(out, axis, inverse=True)
    return out


def compose_key(subject: np.ndarray, role: np.ndarray, mode: str) -> np.ndarray:
    if mode == "global_fft":
        return np.fft.ifftn(np.fft.fftn(subject) * np.fft.fftn(role)).astype(np.complex64)
    d = subject.size
    return (np.sqrt(d) * subject * role).astype(np.complex64)


def bind(key: np.ndarray, value: np.ndarray, mode: str) -> np.ndarray:
    if mode == "global_fft":
        return np.fft.ifftn(np.fft.fftn(key) * np.fft.fftn(value)).astype(np.complex64)
    d = key.size
    return (local_transform(value) * (np.sqrt(d) * key)).astype(np.complex64)


def unbind(memory: np.ndarray, key: np.ndarray, mode: str) -> np.ndarray:
    if mode == "global_fft":
        return np.fft.ifftn(
            np.fft.fftn(memory) * np.conj(np.fft.fftn(key))
        ).astype(np.complex64)
    d = key.size
    decoded = memory * np.conj(np.sqrt(d) * key)
    return local_transform_inverse(decoded).astype(np.complex64)


def similarity_scores(query: np.ndarray, candidates: np.ndarray) -> np.ndarray:
    q = np.asarray(query, dtype=np.complex128).ravel()
    c = np.asarray(candidates, dtype=np.complex128).reshape(len(candidates), -1)
    denom = (np.linalg.norm(q) + 1e-15) * (np.linalg.norm(c, axis=1) + 1e-15)
    return np.abs(c.conj() @ q) / denom


def decode(memory: np.ndarray, subject: np.ndarray, role: np.ndarray,
           candidates: np.ndarray, mode: str) -> tuple[int, float, float]:
    key = compose_key(subject, role, mode)
    recovered = unbind(memory, key, mode)
    scores = similarity_scores(recovered, candidates)
    order = np.argsort(scores)
    best = int(order[-1])
    second = float(scores[order[-2]]) if len(order) > 1 else 0.0
    return best, float(scores[best]), float(scores[best] - second)


def _complex_features(rng: np.random.Generator, count: int, d: int) -> np.ndarray:
    raw = rng.normal(size=(count, d)) + 1j * rng.normal(size=(count, d))
    return (raw / np.sqrt(2.0 * d)).astype(np.complex64)


def _compose_raw(features: np.ndarray, ids: tuple[int, ...]) -> np.ndarray:
    return np.sum(features[np.asarray(ids, dtype=int)], axis=0).astype(np.complex64)


def build_dataset(rng: np.random.Generator) -> dict:
    d = DIMENSION
    subject_features = _complex_features(rng, 80, d)
    subject_ids = [tuple(int(x) for x in rng.choice(80, size=4, replace=False)) for _ in range(64)]
    subject_raw = np.asarray([_compose_raw(subject_features, ids) for ids in subject_ids])

    object_features = _complex_features(rng, 96, d)
    object_ids = [tuple(int(x) for x in rng.choice(96, size=3, replace=False)) for _ in range(32)]
    object_raw = np.asarray([_compose_raw(object_features, ids) for ids in object_ids])

    unknown_features = _complex_features(rng, 80, d)
    unknown_ids = [tuple(int(x) for x in rng.choice(80, size=4, replace=False)) for _ in range(16)]
    unknown_raw = np.asarray([_compose_raw(unknown_features, ids) for ids in unknown_ids])

    targets = rng.integers(0, len(object_raw), size=len(subject_raw))
    alternatives = (targets[48:64] + rng.integers(1, len(object_raw), size=16)) % len(object_raw)

    chain_features = _complex_features(rng, 96, d)
    chain_ids = [tuple(int(x) for x in rng.choice(96, size=4, replace=False)) for _ in range(40)]
    chain_raw = np.asarray([_compose_raw(chain_features, ids) for ids in chain_ids])
    return {
        "subject_raw": subject_raw,
        "subject_feature_rows": [subject_features[np.asarray(ids)] for ids in subject_ids],
        "object_raw": object_raw,
        "unknown_feature_rows": [unknown_features[np.asarray(ids)] for ids in unknown_ids],
        "targets": targets,
        "alternatives": alternatives,
        "chain_raw": chain_raw,
    }


def make_corrupted_query(feature_rows: np.ndarray, dropout: float, noise: float,
                         rng: np.random.Generator) -> np.ndarray:
    count = len(feature_rows)
    keep = max(1, int(round(count * (1.0 - dropout))))
    selected = rng.choice(count, size=keep, replace=False)
    raw = np.sum(feature_rows[selected], axis=0).astype(np.complex64)
    if noise > 0:
        perturbation = rng.normal(size=raw.shape) + 1j * rng.normal(size=raw.shape)
        perturbation = perturbation / (np.linalg.norm(perturbation) + 1e-15)
        raw = raw + (noise * np.linalg.norm(raw) * perturbation).astype(np.complex64)
    return raw


def choose_threshold(examples: list[tuple[float, float, bool]]) -> dict:
    """Calibrate a reject threshold on a disjoint calibration subset."""
    positives = sum(int(label) for _, _, label in examples)
    negatives = len(examples) - positives
    best = (-1.0, 0.0, 0.0, 0.0, 0.0)
    for score_threshold in np.arange(0.10, 0.901, 0.02):
        for margin_threshold in np.arange(0.0, 0.401, 0.01):
            tp = fp = 0
            for score, margin, label in examples:
                accepted = score >= score_threshold and margin >= margin_threshold
                if accepted and label:
                    tp += 1
                elif accepted and not label:
                    fp += 1
            tpr = tp / max(positives, 1)
            tnr = (negatives - fp) / max(negatives, 1)
            balanced = 0.5 * (tpr + tnr)
            # Prefer conservative thresholds on ties, then higher recall.
            candidate = (balanced, score_threshold, margin_threshold, tpr, tnr)
            if candidate[0] > best[0] + 1e-12 or (
                abs(candidate[0] - best[0]) <= 1e-12
                and (candidate[2], candidate[1], candidate[3]) >
                    (best[2], best[1], best[3])
            ):
                best = candidate
    return {
        "score_threshold": float(best[1]),
        "margin_threshold": float(best[2]),
        "calibration_balanced_accuracy": float(best[0]),
        "calibration_known_acceptance": float(best[3]),
        "calibration_negative_rejection": float(best[4]),
        "calibration_examples": len(examples),
    }


def _make_memory(dataset: dict, shape: tuple[int, ...], mode: str,
                 rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    subject_codes = np.asarray([project(x, shape, mode) for x in dataset["subject_raw"]])
    object_codes = np.asarray([project(x, shape, mode) for x in dataset["object_raw"]])
    role = project(_complex_features(rng, 1, DIMENSION)[0], shape, mode)
    memory = np.zeros(shape, dtype=np.complex128)
    for index, subject in enumerate(subject_codes):
        fact_key = compose_key(subject, role, mode)
        memory += bind(fact_key, object_codes[int(dataset["targets"][index])], mode)
        if index >= 48:
            memory += bind(fact_key, object_codes[int(dataset["alternatives"][index - 48])], mode)
    return memory.astype(np.complex64), subject_codes, object_codes, role


def run_one_case(seed: int, topology: str, shape: tuple[int, ...],
                 mode: str) -> dict:
    rng = np.random.default_rng(seed)
    dataset = build_dataset(rng)
    memory, subjects, objects, role = _make_memory(dataset, shape, mode, rng)

    # Calibration uses known, unknown and contradictory examples not used for
    # the reported holdout metrics.
    calibration: list[tuple[float, float, bool]] = []
    for idx in range(24):
        pred, score, margin = decode(memory, subjects[idx], role, objects, mode)
        calibration.append((score, margin, pred == int(dataset["targets"][idx])))
    for idx in range(8):
        unknown = project(_compose_raw(np.asarray(dataset["unknown_feature_rows"][idx]), (0, 1, 2, 3)),
                          shape, mode)
        _, score, margin = decode(memory, unknown, role, objects, mode)
        calibration.append((score, margin, False))
    for idx in range(48, 56):
        pred, score, margin = decode(memory, subjects[idx], role, objects, mode)
        # Contradictory keys are always negative examples for the abstention rule.
        calibration.append((score, margin, False))
    threshold = choose_threshold(calibration)

    unique_results = []
    for idx in range(24, 48):
        pred, score, margin = decode(memory, subjects[idx], role, objects, mode)
        accepted = (score >= threshold["score_threshold"]
                    and margin >= threshold["margin_threshold"])
        unique_results.append({
            "accepted": accepted,
            "correct": pred == int(dataset["targets"][idx]),
            "score": score,
            "margin": margin,
        })

    unknown_results = []
    for idx in range(8, 16):
        unknown = project(_compose_raw(np.asarray(dataset["unknown_feature_rows"][idx]), (0, 1, 2, 3)),
                          shape, mode)
        _, score, margin = decode(memory, unknown, role, objects, mode)
        accepted = (score >= threshold["score_threshold"]
                    and margin >= threshold["margin_threshold"])
        unknown_results.append({"accepted": accepted, "score": score, "margin": margin})

    contradiction_results = []
    for idx in range(56, 64):
        _, score, margin = decode(memory, subjects[idx], role, objects, mode)
        accepted = (score >= threshold["score_threshold"]
                    and margin >= threshold["margin_threshold"])
        contradiction_results.append({"accepted": accepted, "score": score, "margin": margin})

    corruption_results = []
    for dropout, noise in CORRUPTIONS:
        records = []
        for idx in range(24, 48):
            query_raw = make_corrupted_query(
                dataset["subject_feature_rows"][idx], dropout, noise, rng
            )
            query = project(query_raw, shape, mode)
            pred, score, margin = decode(memory, query, role, objects, mode)
            accepted = (score >= threshold["score_threshold"]
                        and margin >= threshold["margin_threshold"])
            records.append({
                "accepted": accepted,
                "correct": pred == int(dataset["targets"][idx]),
                "score": score,
                "margin": margin,
            })
        accepted = [x for x in records if x["accepted"]]
        corruption_results.append({
            "dropout_fraction": dropout,
            "noise_sigma": noise,
            "queries": len(records),
            "top1_accuracy": sum(int(x["correct"]) for x in records) / len(records),
            "coverage": len(accepted) / len(records),
            "selective_accuracy": (
                sum(int(x["correct"]) for x in accepted) / len(accepted)
                if accepted else 0.0
            ),
            "mean_top_score": float(np.mean([x["score"] for x in records])),
            "mean_margin": float(np.mean([x["margin"] for x in records])),
        })

    # Closed candidate vocabulary for the chain is a controlled readout task:
    # the first decoded node becomes the second query.
    nodes = np.asarray([project(x, shape, mode) for x in dataset["chain_raw"]])
    role_one = project(_complex_features(rng, 1, DIMENSION)[0], shape, mode)
    role_two = project(_complex_features(rng, 1, DIMENSION)[0], shape, mode)
    memory_one = np.zeros(shape, dtype=np.complex128)
    memory_two = np.zeros(shape, dtype=np.complex128)
    chain_count = 32
    middles = [(i * 7 + 3) % 40 for i in range(chain_count)]
    targets = [(m * 11 + 5) % 40 for m in middles]
    for i in range(chain_count):
        key_one = compose_key(nodes[i], role_one, mode)
        key_two = compose_key(nodes[middles[i]], role_two, mode)
        memory_one += bind(key_one, nodes[middles[i]], mode)
        memory_two += bind(key_two, nodes[targets[i]], mode)
    hop_one = hop_two = 0
    for i in range(chain_count):
        first, _, _ = decode(memory_one, nodes[i], role_one, nodes, mode)
        hop_one += int(first == middles[i])
        # Reuse the decoded candidate, not the known correct intermediate.
        second, _, _ = decode(memory_two, nodes[first], role_two, nodes, mode)
        hop_two += int(second == targets[i])

    def rates(records: list[dict]) -> dict:
        accepted = [x for x in records if x["accepted"]]
        return {
            "queries": len(records),
            "accepted": len(accepted),
            "acceptance_rate": len(accepted) / len(records),
            "mean_score": float(np.mean([x["score"] for x in records])),
            "mean_margin": float(np.mean([x["margin"] for x in records])),
        }

    return {
        "topology": topology,
        "shape": list(shape),
        "mode": mode,
        "dimension": DIMENSION,
        "fact_count": 80,
        "unique_holdout": {
            **rates(unique_results),
            "correct_top1": sum(int(x["correct"]) for x in unique_results),
            "top1_accuracy": sum(int(x["correct"]) for x in unique_results) / len(unique_results),
            "selective_accuracy": (
                sum(int(x["correct"]) for x in unique_results if x["accepted"]) /
                max(sum(int(x["accepted"]) for x in unique_results), 1)
            ),
        },
        "unknown_holdout": {
            **rates(unknown_results),
            "false_accept_rate": sum(int(x["accepted"]) for x in unknown_results) / len(unknown_results),
        },
        "contradiction_holdout": {
            **rates(contradiction_results),
            "abstention_rate": 1.0 - sum(int(x["accepted"]) for x in contradiction_results) / len(contradiction_results),
        },
        "abstention_calibration": threshold,
        "corruption_sweep": corruption_results,
        "two_hop_feedback": {
            "chains": chain_count,
            "hop1_hits": hop_one,
            "hop1_accuracy": hop_one / chain_count,
            "hop2_hits": hop_two,
            "hop2_accuracy": hop_two / chain_count,
        },
        "association_bytes": int(memory.nbytes),
        "candidate_codebook_bytes": int(objects.nbytes),
    }


def run_worker(shard_index: int, arch: str, output_dir: Path) -> dict:
    if shard_index not in (0, 1):
        raise ValueError("shard_index must be 0 or 1")
    seed = 20270130 + shard_index * 3001
    started = time.perf_counter()
    cases = []
    for topology, shape in SHAPES.items():
        for mode in MODES:
            cases.append(run_one_case(seed, topology, shape, mode))
    report = {
        "schema": "matrixflow-projection-dynamics-pil003-v1",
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
            "global_fft": "global circular convolution binding and FFT correlation unbinding",
            "local_butterfly": "unitary nearest-neighbour 2x2 butterfly mixing along each tensor axis, phase-key binding, inverse local mixing on read",
            "entity_structure": "entities composed from overlapping sets of latent complex feature vectors",
            "open_set": "score and top-two margin thresholds calibrated on disjoint known/unknown/contradictory examples",
            "feedback": "decoded hop-one entity is reused as the hop-two query",
            "not_physical_optics": True,
            "not_candidate_free": "candidate vocabulary is supplied to the decoder; unknown subjects are tested for abstention",
        },
        "cases": cases,
        "elapsed_seconds": time.perf_counter() - started,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"pil003-{arch}-shard-{shard_index}.json"
    path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard-index", type=int, required=True)
    parser.add_argument("--arch", choices=("x86_64", "aarch64"), required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("pil003-results"))
    args = parser.parse_args()
    run_worker(args.shard_index, args.arch, args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""CPU-only phase-coded information projection and associative-recall lab.

The complex arrays are a numerical, photonic-inspired model. They do not
simulate photons or claim optical hardware performance.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path
from typing import Iterable

import numpy as np

TOPOLOGIES: dict[str, tuple[int, ...]] = {
    "2d": (16, 16),
    "3d": (8, 8, 4),
    "4d": (4, 4, 4, 4),
    "6d": (4, 4, 2, 2, 2, 2),
}
DEFAULT_LOADS = (8, 16, 32, 64)


def _validate_shape(shape: Iterable[int]) -> tuple[int, ...]:
    result = tuple(int(x) for x in shape)
    if len(result) not in (2, 3, 4, 6) or any(x < 2 for x in result):
        raise ValueError("shape must have 2, 3, 4 or 6 axes, each at least 2")
    return result


def random_phase_code(rng: np.random.Generator, shape: tuple[int, ...]) -> np.ndarray:
    """Unit-norm complex code with unit-magnitude multidimensional spectrum."""
    shape = _validate_shape(shape)
    spectrum = np.exp(1j * rng.uniform(-np.pi, np.pi, size=shape))
    return np.fft.ifftn(spectrum)


def phase_project(field: np.ndarray) -> np.ndarray:
    """Project a field onto the unit-magnitude Fourier-spectrum manifold."""
    field = np.asarray(field, dtype=np.complex128)
    if field.ndim not in (2, 3, 4, 6):
        raise ValueError("field must have 2, 3, 4 or 6 dimensions")
    spectrum = np.fft.fftn(field)
    return np.fft.ifftn(np.exp(1j * np.angle(spectrum)))


def bind(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Circular-convolution binding, expressed as spectral multiplication."""
    if left.shape != right.shape:
        raise ValueError("bound fields must have matching shapes")
    return np.fft.ifftn(np.fft.fftn(left) * np.fft.fftn(right))


def unbind(memory_field: np.ndarray, cue: np.ndarray) -> np.ndarray:
    """Correlation-style unbinding of a key from a superposed field."""
    if memory_field.shape != cue.shape:
        raise ValueError("memory and cue fields must have matching shapes")
    return np.fft.ifftn(np.fft.fftn(memory_field) * np.conj(np.fft.fftn(cue)))


def similarity(left: np.ndarray, right: np.ndarray) -> float:
    """Global-phase-invariant normalized complex correlation magnitude."""
    a = np.asarray(left, dtype=np.complex128).ravel()
    b = np.asarray(right, dtype=np.complex128).ravel()
    denom = float(np.linalg.norm(a) * np.linalg.norm(b)) + 1e-15
    return float(abs(np.vdot(a, b)) / denom)


def nearest_code_index(query: np.ndarray, codebook: np.ndarray) -> tuple[int, float]:
    scores = np.asarray([similarity(query, candidate) for candidate in codebook])
    index = int(np.argmax(scores))
    return index, float(scores[index])


def dense_associator(keys: np.ndarray, values: np.ndarray) -> np.ndarray:
    """D-by-D dense complex outer-product memory baseline."""
    key_rows = keys.reshape(len(keys), -1)
    value_rows = values.reshape(len(values), -1)
    return value_rows.T @ key_rows.conj()


def _complex_noise(rng: np.random.Generator, shape: tuple[int, ...], sigma: float) -> np.ndarray:
    count = int(np.prod(shape))
    return sigma * (rng.normal(size=shape) + 1j * rng.normal(size=shape)) / np.sqrt(2.0 * count)


def run_association_sweep(
    rng: np.random.Generator,
    shape_name: str,
    shape: tuple[int, ...],
    loads: tuple[int, ...] = DEFAULT_LOADS,
) -> list[dict]:
    dimension = int(np.prod(shape))
    results = []
    for load in loads:
        keys = np.asarray([random_phase_code(rng, shape) for _ in range(load)])
        values = np.asarray([random_phase_code(rng, shape) for _ in range(load)])

        build_start = time.perf_counter()
        trace = np.sum(np.asarray([bind(k, v) for k, v in zip(keys, values)]), axis=0)
        holographic_build_seconds = time.perf_counter() - build_start

        dense_start = time.perf_counter()
        dense = dense_associator(keys, values)
        dense_build_seconds = time.perf_counter() - dense_start

        holo_start = time.perf_counter()
        holo_hits = 0
        for index, key in enumerate(keys):
            recovered = unbind(trace, key)
            decoded, _ = nearest_code_index(recovered, values)
            holo_hits += int(decoded == index)
        holo_query_seconds = time.perf_counter() - holo_start

        dense_start = time.perf_counter()
        dense_hits = 0
        flat_values = values.reshape(load, dimension)
        for index, key in enumerate(keys):
            recovered = dense @ key.ravel()
            decoded, _ = nearest_code_index(recovered, flat_values)
            dense_hits += int(decoded == index)
        dense_query_seconds = time.perf_counter() - dense_start

        noise_results = []
        for sigma in (0.25, 0.50):
            holo_raw_hits = holo_projected_hits = 0
            dense_raw_hits = dense_projected_hits = 0
            for index, key in enumerate(keys):
                noisy = key + _complex_noise(rng, shape, sigma)
                projected_key = phase_project(noisy)
                holo_raw = unbind(trace, noisy)
                holo_projected = unbind(trace, projected_key)
                dense_raw = dense @ noisy.ravel()
                dense_projected = dense @ projected_key.ravel()
                holo_raw_index, _ = nearest_code_index(holo_raw, values)
                holo_projected_index, _ = nearest_code_index(holo_projected, values)
                dense_raw_index, _ = nearest_code_index(dense_raw, flat_values)
                dense_projected_index, _ = nearest_code_index(dense_projected, flat_values)
                holo_raw_hits += int(holo_raw_index == index)
                holo_projected_hits += int(holo_projected_index == index)
                dense_raw_hits += int(dense_raw_index == index)
                dense_projected_hits += int(dense_projected_index == index)
            noise_results.append({
                "noise_sigma": sigma,
                "holographic_raw_hits": holo_raw_hits,
                "holographic_phase_projected_hits": holo_projected_hits,
                "dense_raw_hits": dense_raw_hits,
                "dense_phase_projected_hits": dense_projected_hits,
                "queries": load,
            })

        # This compares the association cores only; both systems still need the
        # same candidate vocabulary for nearest-neighbour decoding.
        holo_bytes = int(trace.nbytes)
        dense_bytes = int(dense.nbytes)
        results.append({
            "topology": shape_name,
            "shape": list(shape),
            "dimensions": len(shape),
            "vector_length": dimension,
            "load": load,
            "holographic": {
                "hits": holo_hits,
                "queries": load,
                "accuracy": holo_hits / load,
                "build_seconds": holographic_build_seconds,
                "query_seconds": holo_query_seconds,
                "association_bytes": holo_bytes,
            },
            "dense_matrix": {
                "hits": dense_hits,
                "queries": load,
                "accuracy": dense_hits / load,
                "build_seconds": dense_build_seconds,
                "query_seconds": dense_query_seconds,
                "association_bytes": dense_bytes,
            },
            "dense_to_holographic_memory_ratio": dense_bytes / max(holo_bytes, 1),
            "noise_sweep": noise_results,
        })
    return results


def run_relational_chain(
    rng: np.random.Generator,
    shape_name: str,
    shape: tuple[int, ...],
    chain_count: int = 8,
    distractor_count: int = 8,
) -> dict:
    """Two-hop relation retrieval with decoded output fed into the next query."""
    entities = [random_phase_code(rng, shape) for _ in range(2 * chain_count + 1 + distractor_count)]
    relation_one = random_phase_code(rng, shape)
    relation_two = random_phase_code(rng, shape)
    links: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    facts: list[tuple[np.ndarray, np.ndarray]] = []
    for index in range(chain_count):
        subject = entities[2 * index]
        middle = entities[2 * index + 1]
        target = entities[2 * index + 2]
        links.append((subject, middle, target))
        facts.append((bind(subject, relation_one), middle))
        facts.append((bind(middle, relation_two), target))

    field_memory = np.sum(np.asarray([bind(key, value) for key, value in facts]), axis=0)
    dense_keys = np.asarray([key for key, _ in facts])
    dense_values = np.asarray([value for _, value in facts])
    dense_memory = dense_associator(dense_keys, dense_values)

    holo_first_hits = holo_second_hits = 0
    dense_first_hits = dense_second_hits = 0
    first_scores: list[float] = []
    second_scores: list[float] = []
    for subject, expected_middle, expected_target in links:
        first_key = bind(subject, relation_one)
        first_field = unbind(field_memory, first_key)
        middle_index, middle_score = nearest_code_index(first_field, np.asarray(entities))
        decoded_middle = entities[middle_index]
        holo_first_hits += int(similarity(decoded_middle, expected_middle) > 1.0 - 1e-10)
        first_scores.append(middle_score)

        second_key = bind(decoded_middle, relation_two)
        second_field = unbind(field_memory, second_key)
        target_index, target_score = nearest_code_index(second_field, np.asarray(entities))
        decoded_target = entities[target_index]
        holo_second_hits += int(similarity(decoded_target, expected_target) > 1.0 - 1e-10)
        second_scores.append(target_score)

        dense_first_field = dense_memory @ first_key.ravel()
        dense_middle_index, _ = nearest_code_index(dense_first_field, np.asarray(entities))
        decoded_dense_middle = entities[dense_middle_index]
        dense_first_hits += int(similarity(decoded_dense_middle, expected_middle) > 1.0 - 1e-10)
        dense_second_key = bind(decoded_dense_middle, relation_two)
        dense_second_field = dense_memory @ dense_second_key.ravel()
        dense_target_index, _ = nearest_code_index(dense_second_field, np.asarray(entities))
        decoded_dense_target = entities[dense_target_index]
        dense_second_hits += int(similarity(decoded_dense_target, expected_target) > 1.0 - 1e-10)

    return {
        "topology": shape_name,
        "shape": list(shape),
        "dimensions": len(shape),
        "chain_count": chain_count,
        "fact_count": len(facts),
        "candidate_entity_count": len(entities),
        "holographic_feedback": {
            "hop1_hits": holo_first_hits,
            "hop1_accuracy": holo_first_hits / chain_count,
            "hop2_hits": holo_second_hits,
            "hop2_accuracy": holo_second_hits / chain_count,
            "mean_hop1_candidate_similarity": float(np.mean(first_scores)),
            "mean_hop2_candidate_similarity": float(np.mean(second_scores)),
        },
        "dense_matrix_baseline": {
            "hop1_hits": dense_first_hits,
            "hop1_accuracy": dense_first_hits / chain_count,
            "hop2_hits": dense_second_hits,
            "hop2_accuracy": dense_second_hits / chain_count,
        },
    }


def run_worker(shard_index: int, arch: str, output_dir: Path) -> dict:
    if shard_index not in (0, 1):
        raise ValueError("shard_index must be 0 or 1")
    seed = 20270102 + shard_index * 1009
    rng = np.random.default_rng(seed)
    started = time.perf_counter()
    association = []
    chains = []
    for name, shape in TOPOLOGIES.items():
        association.extend(run_association_sweep(rng, name, shape))
        # Independent deterministic stream prevents the preceding sweep from
        # changing the relational test inputs.
        chain_seed = seed + 500_000 + len(chains) * 101
        chains.append(run_relational_chain(np.random.default_rng(chain_seed), name, shape))
    report = {
        "schema": "matrixflow-projection-intelligence-worker-v1",
        "worker": {
            "arch": arch,
            "machine": platform.machine(),
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "shard_index": shard_index,
            "seed": seed,
            "cpu_only": True,
        },
        "model_notes": {
            "binding": "multidimensional circular convolution via FFT-domain multiplication",
            "unbinding": "matched correlation via conjugate spectrum multiplication",
            "bundling": "linear superposition of bound key-value fields",
            "readout": "nearest candidate by normalized complex correlation magnitude",
            "feedback": "decoded hop-one entity is reused as the hop-two query subject",
            "not_physical_optics": True,
        },
        "association_sweep": association,
        "relational_chains": chains,
        "elapsed_seconds": time.perf_counter() - started,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"projection-{arch}-shard-{shard_index}.json"
    path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard-index", type=int, required=True)
    parser.add_argument("--arch", required=True, choices=("x86_64", "aarch64"))
    parser.add_argument("--output-dir", type=Path, default=Path("projection-results"))
    args = parser.parse_args()
    run_worker(args.shard_index, args.arch, args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

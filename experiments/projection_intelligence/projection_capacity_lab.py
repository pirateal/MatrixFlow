#!/usr/bin/env python3
"""PIL-002: field-size, superposition-load and spectral phase-precision sweep."""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

SHAPES: dict[int, dict[str, tuple[int, ...]]] = {
    256: {
        "2d": (16, 16), "3d": (8, 8, 4),
        "4d": (4, 4, 4, 4), "6d": (4, 4, 2, 2, 2, 2),
    },
    1024: {
        "2d": (32, 32), "3d": (16, 8, 8),
        "4d": (8, 8, 4, 4), "6d": (4, 4, 4, 4, 2, 2),
    },
    4096: {
        "2d": (64, 64), "3d": (16, 16, 16),
        "4d": (8, 8, 8, 8), "6d": (4, 4, 4, 4, 4, 4),
    },
    16384: {
        "2d": (128, 128), "3d": (32, 16, 32),
        "4d": (8, 8, 8, 8, 4), "6d": (8, 8, 4, 4, 4, 4),
    },
}
PRECISIONS: dict[str, int | None] = {"2bit": 4, "4bit": 16, "8bit": 256, "full": None}
LOADS = (8, 16, 32, 64)


def make_code(rng: np.random.Generator, shape: tuple[int, ...],
              phase_levels: int | None) -> np.ndarray:
    phase = rng.uniform(-np.pi, np.pi, size=shape)
    if phase_levels is not None:
        step = (2.0 * np.pi) / phase_levels
        phase = np.round((phase + np.pi) / step) * step - np.pi
    spectrum = np.exp(1j * phase).astype(np.complex64)
    return np.fft.ifftn(spectrum).astype(np.complex64)


def recall_sweep(rng: np.random.Generator, shape: tuple[int, ...],
                 precision_name: str, phase_levels: int | None,
                 load: int) -> dict:
    started = time.perf_counter()
    keys = [make_code(rng, shape, phase_levels) for _ in range(load)]
    values = [make_code(rng, shape, phase_levels) for _ in range(load)]

    # Store the bundled convolution in its spectral representation. It is
    # equivalent to the FFT of the spatial-domain superposition trace.
    memory_spectrum = np.zeros(shape, dtype=np.complex64)
    for key, value in zip(keys, values):
        product = (np.fft.fftn(key) * np.fft.fftn(value)).astype(np.complex64)
        memory_spectrum += product

    build_seconds = time.perf_counter() - started
    query_started = time.perf_counter()
    recovered = np.empty((load, int(np.prod(shape))), dtype=np.complex64)
    for index, key in enumerate(keys):
        field = np.fft.ifftn(
            memory_spectrum * np.conj(np.fft.fftn(key))
        ).astype(np.complex64)
        recovered[index] = field.ravel()

    candidate_matrix = np.asarray([value.ravel() for value in values], dtype=np.complex64)
    # Candidate code norms are close to one; normalize explicitly so small
    # quantization/numeric differences cannot bias the matching scores.
    candidate_norms = np.linalg.norm(candidate_matrix, axis=1) + 1e-15
    query_norms = np.linalg.norm(recovered, axis=1, keepdims=True) + 1e-15
    scores = np.abs(recovered @ candidate_matrix.conj().T)
    scores /= query_norms
    scores /= candidate_norms[None, :]
    predictions = np.argmax(scores, axis=1)
    hits = int(np.count_nonzero(predictions == np.arange(load)))
    query_seconds = time.perf_counter() - query_started

    return {
        "precision": precision_name,
        "phase_levels": phase_levels,
        "load": load,
        "hits": hits,
        "queries": load,
        "accuracy": hits / load,
        "association_field_bytes": int(memory_spectrum.nbytes),
        "key_codebook_bytes": int(sum(x.nbytes for x in keys)),
        "value_codebook_bytes": int(sum(x.nbytes for x in values)),
        "total_reported_bytes": int(memory_spectrum.nbytes + sum(x.nbytes for x in keys + values)),
        "build_seconds": build_seconds,
        "query_seconds": query_seconds,
        "elapsed_seconds": time.perf_counter() - started,
        "mean_correct_score": float(np.mean(scores[np.arange(load), np.arange(load)])),
        "mean_best_score": float(np.mean(np.max(scores, axis=1))),
    }


def run_worker(shard_index: int, arch: str, output_dir: Path) -> dict:
    if shard_index not in (0, 1):
        raise ValueError("shard_index must be 0 or 1")
    sizes = (256, 1024) if shard_index == 0 else (4096, 16384)
    seed = 20270120 + shard_index * 2029
    rng = np.random.default_rng(seed)
    started = time.perf_counter()
    results = []
    for dimension in sizes:
        for topology, shape in SHAPES[dimension].items():
            for precision_name, phase_levels in PRECISIONS.items():
                for load in LOADS:
                    item = recall_sweep(rng, shape, precision_name, phase_levels, load)
                    item.update({
                        "dimension": dimension,
                        "topology": topology,
                        "shape": list(shape),
                    })
                    results.append(item)

    report = {
        "schema": "matrixflow-projection-capacity-pil002-v1",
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
            "projection": "unit-magnitude multidimensional Fourier phase code",
            "binding": "circular convolution via spectral multiplication",
            "bundling": "linear superposition in spectral domain",
            "retrieval": "conjugate-spectrum unbinding plus normalized complex correlation",
            "phase_precisions": {
                "2bit": "4 discrete spectral phase levels",
                "4bit": "16 discrete spectral phase levels",
                "8bit": "256 discrete spectral phase levels",
                "full": "unquantized float phase before complex64 field storage",
            },
            "complex_storage": "complex64 for field, codebooks and spectra",
            "field_sizes": list(sizes),
            "loads": list(LOADS),
            "not_physical_optics": True,
        },
        "results": results,
        "elapsed_seconds": time.perf_counter() - started,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"capacity-{arch}-shard-{shard_index}.json"
    path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard-index", type=int, required=True)
    parser.add_argument("--arch", choices=("x86_64", "aarch64"), required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("capacity-results"))
    args = parser.parse_args()
    run_worker(args.shard_index, args.arch, args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

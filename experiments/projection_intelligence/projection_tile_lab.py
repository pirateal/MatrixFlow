#!/usr/bin/env python3
"""PIL-005: cache-local tiled evaluation of factorised neighbour masks."""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

from projection_structure_lab import (
    make_factorized_feedback_factors,
    phase_code,
    phase_projection,
    axis_local_factorized_feedback,
)

SHAPES = {
    1024: {"2d": (32, 32), "4d": (4, 4, 8, 8)},
    4096: {"2d": (64, 64), "4d": (8, 8, 8, 8)},
}
TILE_SIZES = (16, 32, 64, 128)


def axis_local_factorized_feedback_tiled(
    field: np.ndarray,
    factors: tuple[list[np.ndarray], list[np.ndarray]],
    axis: int,
    tile_size: int,
    iterations: int = 2,
) -> np.ndarray:
    """Apply local coupling in flat tiles without materialising full masks.

    The interaction remains periodic along the selected tensor axis. Only
    tile-sized index, coefficient and neighbour arrays are formed. A global
    phase-manifold projection still follows each local pass.
    """
    if tile_size < 1:
        raise ValueError("tile_size must be positive")
    shape = tuple(int(x) for x in field.shape)
    if axis < 0 or axis >= len(shape):
        raise ValueError("axis is outside the field rank")
    left_vectors, right_vectors = factors
    if len(left_vectors) != len(shape) or len(right_vectors) != len(shape):
        raise ValueError("factor count must equal tensor rank")
    if any(len(v) != n for v, n in zip(left_vectors, shape)):
        raise ValueError("left factor lengths do not match field shape")
    if any(len(v) != n for v, n in zip(right_vectors, shape)):
        raise ValueError("right factor lengths do not match field shape")

    total = int(np.prod(shape))
    axis_length = shape[axis]
    axis_stride = int(np.prod(shape[axis + 1:])) if axis + 1 < len(shape) else 1
    state = np.asarray(field, dtype=np.complex64).copy()

    strides = []
    for index in range(len(shape)):
        strides.append(int(np.prod(shape[index + 1:])) if index + 1 < len(shape) else 1)

    for _ in range(iterations):
        source = state.reshape(-1)
        destination = np.empty_like(source)

        for start in range(0, total, tile_size):
            end = min(total, start + tile_size)
            indices = np.arange(start, end, dtype=np.int64)
            left_coeff = np.ones(end - start, dtype=np.complex64)
            right_coeff = np.ones(end - start, dtype=np.complex64)

            for dim, length in enumerate(shape):
                coordinate = (indices // strides[dim]) % length
                left_coeff *= left_vectors[dim][coordinate]
                right_coeff *= right_vectors[dim][coordinate]

            axis_coordinate = (indices // axis_stride) % axis_length
            minus_delta = ((axis_coordinate - 1) % axis_length) - axis_coordinate
            plus_delta = ((axis_coordinate + 1) % axis_length) - axis_coordinate
            minus_indices = indices + minus_delta * axis_stride
            plus_indices = indices + plus_delta * axis_stride

            destination[start:end] = (
                source[indices]
                + 0.42 * left_coeff * source[minus_indices]
                + 0.30 * right_coeff * source[plus_indices]
            )

        state = phase_projection(destination.reshape(shape))

    return state


def _timed(callable_fn, repeats: int = 3) -> tuple[np.ndarray, float]:
    durations = []
    result = None
    for _ in range(repeats):
        started = time.perf_counter()
        result = callable_fn()
        durations.append(time.perf_counter() - started)
    assert result is not None
    return result, float(np.median(durations))


def run_worker(shard_index: int, arch: str, output_dir: Path) -> dict:
    if shard_index not in (0, 1):
        raise ValueError("shard_index must be 0 or 1")
    dimension = 1024 if shard_index == 0 else 4096
    seed = 20270205 + shard_index * 5003
    rng = np.random.default_rng(seed)
    started = time.perf_counter()
    results = []

    for topology, shape in SHAPES[dimension].items():
        local_rng = np.random.default_rng(seed + len(topology) * 31 + dimension)
        field = phase_code(local_rng, shape)
        factors = make_factorized_feedback_factors(local_rng, shape)[0]
        axis = 0
        full_call = lambda: axis_local_factorized_feedback(
            field, factors, axis=axis, iterations=2
        )
        full_result, full_seconds = _timed(full_call, repeats=3)

        tile_rows = []
        for tile_size in TILE_SIZES:
            tiled_call = lambda tile_size=tile_size: axis_local_factorized_feedback_tiled(
                field, factors, axis=axis, tile_size=tile_size, iterations=2
            )
            tiled_result, tiled_seconds = _timed(tiled_call, repeats=3)
            difference = tiled_result - full_result
            relative_error = float(
                np.linalg.norm(difference) / (np.linalg.norm(full_result) + 1e-15)
            )
            max_abs_error = float(np.max(np.abs(difference)))
            effective_tile = min(tile_size, dimension)
            tile_rows.append({
                "tile_size": tile_size,
                "effective_tile_size": effective_tile,
                "relative_output_error": relative_error,
                "max_abs_output_error": max_abs_error,
                "median_seconds": tiled_seconds,
                "speed_ratio_vs_full": full_seconds / max(tiled_seconds, 1e-15),
                "estimated_tile_scratch_bytes": int(effective_tile * 128),
            })

        axis_vector_bytes = int(sum(v.nbytes for pair in factors for v in pair))
        full_mask_pair_bytes = int(2 * dimension * np.dtype(np.complex64).itemsize)
        results.append({
            "dimension": dimension,
            "topology": topology,
            "shape": list(shape),
            "tensor_rank": len(shape),
            "axis": axis,
            "iterations": 2,
            "full_mask_reference": {
                "median_seconds": full_seconds,
                "persistent_factor_bytes": axis_vector_bytes,
                "expanded_mask_pair_bytes": full_mask_pair_bytes,
            },
            "tiled": tile_rows,
        })

    report = {
        "schema": "matrixflow-projection-tile-pil005-v1",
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
            "operation": "two iterations of factorised local neighbour coupling followed by a global phase-manifold projection",
            "tile_sizes": list(TILE_SIZES),
            "repeats_per_configuration": 3,
            "timing_statistic": "median",
            "scratch_estimate": "128 bytes per tile cell, excluding FFT workspace and the two full field buffers",
            "full_mask_materialisation_avoided": True,
            "not_physical_optics": True,
        },
        "results": results,
        "elapsed_seconds": time.perf_counter() - started,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"tile-{arch}-shard-{shard_index}.json"
    path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard-index", type=int, required=True)
    parser.add_argument("--arch", choices=("x86_64", "aarch64"), required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("tile-results"))
    args = parser.parse_args()
    run_worker(args.shard_index, args.arch, args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

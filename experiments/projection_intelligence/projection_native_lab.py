#!/usr/bin/env python3
"""PIL-006: native C11 local coupling with NumPy phase projection."""
from __future__ import annotations

import argparse
import ctypes
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

from projection_structure_lab import (
    axis_local_factorized_feedback,
    make_factorized_feedback_factors,
    phase_code,
    phase_projection,
)
from projection_tile_lab import axis_local_factorized_feedback_tiled

SHAPES = {
    1024: {"2d": (32, 32), "4d": (4, 4, 8, 8)},
    4096: {"2d": (64, 64), "4d": (8, 8, 8, 8)},
}
TILE_SIZES = (16, 32, 64, 128)


class Complex32(ctypes.Structure):
    _fields_ = [("real", ctypes.c_float), ("imag", ctypes.c_float)]


Complex32Ptr = ctypes.POINTER(Complex32)


def _axis_strides(shape: tuple[int, ...]) -> tuple[int, ...]:
    strides = [1] * len(shape)
    for i in range(len(shape) - 2, -1, -1):
        strides[i] = strides[i + 1] * shape[i + 1]
    return tuple(strides)


class NativeTileKernel:
    def __init__(self, library_path: Path):
        self.library = ctypes.CDLL(str(library_path.resolve()))
        self.function = self.library.mf_projection_local_update
        self.function.argtypes = [
            Complex32Ptr,
            Complex32Ptr,
            ctypes.c_int64,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int,
            ctypes.POINTER(Complex32Ptr),
            ctypes.POINTER(Complex32Ptr),
            ctypes.c_int64,
        ]
        self.function.restype = ctypes.c_int

    def update(
        self,
        source: np.ndarray,
        destination: np.ndarray,
        factors: tuple[list[np.ndarray], list[np.ndarray]],
        axis: int,
        tile_size: int,
    ) -> None:
        source = np.ascontiguousarray(source, dtype=np.complex64)
        if destination.shape != source.shape or destination.dtype != np.complex64:
            raise ValueError("destination must match source shape and complex64 dtype")
        shape = tuple(int(x) for x in source.shape)
        rank = len(shape)
        if rank not in (2, 3, 4, 6):
            raise ValueError("supported tensor ranks are 2, 3, 4 and 6")
        if tile_size <= 0:
            raise ValueError("tile_size must be positive")

        dims = (ctypes.c_int64 * rank)(*shape)
        strides = (ctypes.c_int64 * rank)(*_axis_strides(shape))
        left_vectors, right_vectors = factors
        left_ptrs = (Complex32Ptr * rank)()
        right_ptrs = (Complex32Ptr * rank)()
        keepalive = []
        for dim in range(rank):
            left = np.ascontiguousarray(left_vectors[dim], dtype=np.complex64)
            right = np.ascontiguousarray(right_vectors[dim], dtype=np.complex64)
            left_ptrs[dim] = left.ctypes.data_as(Complex32Ptr)
            right_ptrs[dim] = right.ctypes.data_as(Complex32Ptr)
            keepalive.extend((left, right))

        status = self.function(
            source.ctypes.data_as(Complex32Ptr),
            destination.ctypes.data_as(Complex32Ptr),
            int(source.size),
            rank,
            dims,
            strides,
            int(axis),
            left_ptrs,
            right_ptrs,
            int(tile_size),
        )
        if status != 0:
            raise RuntimeError(f"native local update returned status {status}")


def axis_local_factorized_feedback_native(
    kernel: NativeTileKernel,
    field: np.ndarray,
    factors: tuple[list[np.ndarray], list[np.ndarray]],
    axis: int,
    tile_size: int,
    iterations: int = 2,
) -> np.ndarray:
    state = np.ascontiguousarray(field, dtype=np.complex64)
    for _ in range(iterations):
        destination = np.empty_like(state)
        kernel.update(state, destination, factors, axis, tile_size)
        state = np.ascontiguousarray(phase_projection(destination), dtype=np.complex64)
    return state


def _timed(call, repeats: int = 5) -> tuple[np.ndarray, float]:
    samples = []
    output = None
    for _ in range(repeats):
        start = time.perf_counter()
        output = call()
        samples.append(time.perf_counter() - start)
    assert output is not None
    return output, float(np.median(samples))


def run_worker(shard_index: int, arch: str, library_path: Path,
               output_dir: Path) -> dict:
    if shard_index not in (0, 1):
        raise ValueError("shard_index must be 0 or 1")
    dimension = 1024 if shard_index == 0 else 4096
    seed = 20270206 + shard_index * 6007
    rng = np.random.default_rng(seed)
    kernel = NativeTileKernel(library_path)
    started = time.perf_counter()
    results = []

    for topology, shape in SHAPES[dimension].items():
        local_rng = np.random.default_rng(seed + dimension + len(topology) * 41)
        field = phase_code(local_rng, shape)
        factors = make_factorized_feedback_factors(local_rng, shape)[0]
        axis = 0

        reference, reference_seconds = _timed(
            lambda: axis_local_factorized_feedback(field, factors, axis, iterations=2),
            repeats=5,
        )
        python_tiled, python_seconds = _timed(
            lambda: axis_local_factorized_feedback_tiled(
                field, factors, axis, tile_size=128, iterations=2
            ),
            repeats=3,
        )

        native_rows = []
        for tile_size in TILE_SIZES:
            native_output, native_seconds = _timed(
                lambda tile_size=tile_size: axis_local_factorized_feedback_native(
                    kernel, field, factors, axis, tile_size, iterations=2
                ),
                repeats=5,
            )
            native_error = float(
                np.linalg.norm(native_output - reference)
                / (np.linalg.norm(reference) + 1e-15)
            )
            python_error = float(
                np.linalg.norm(python_tiled - reference)
                / (np.linalg.norm(reference) + 1e-15)
            )
            native_rows.append({
                "tile_size": tile_size,
                "median_seconds": native_seconds,
                "speed_ratio_vs_numpy_reference": reference_seconds / max(native_seconds, 1e-15),
                "relative_error_vs_reference": native_error,
                "python_tile128_seconds": python_seconds,
                "python_tile128_relative_error": python_error,
                "speed_ratio_vs_python_tile128": python_seconds / max(native_seconds, 1e-15),
                "native_dynamic_tile_arrays_bytes": 0,
            })

        factor_bytes = int(sum(x.nbytes for pair in factors for x in pair))
        full_mask_pair_bytes = int(2 * dimension * np.dtype(np.complex64).itemsize)
        results.append({
            "dimension": dimension,
            "topology": topology,
            "shape": list(shape),
            "tensor_rank": len(shape),
            "axis": axis,
            "iterations": 2,
            "reference": {
                "implementation": "vectorised NumPy full-mask reference",
                "median_seconds": reference_seconds,
                "association_field_bytes": int(dimension * 8),
                "expanded_mask_pair_bytes": full_mask_pair_bytes,
                "persistent_factor_bytes": factor_bytes,
            },
            "native_tiles": native_rows,
        })

    report = {
        "schema": "matrixflow-projection-native-tile-pil006-v1",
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
            "native_kernel": "C11 scalar-complex local update, coefficients generated from per-axis vectors for each output element",
            "phase_projection": "NumPy complex64 FFT phase-manifold projection after every local update iteration",
            "tile_sizes": list(TILE_SIZES),
            "native_repeats": 5,
            "reference_repeats": 5,
            "timing_statistic": "median",
            "native_full_masks_materialized": False,
            "native_temporary_index_or_neighbour_arrays": False,
            "full_input_output_fields_required": True,
            "not_physical_optics": True,
        },
        "results": results,
        "elapsed_seconds": time.perf_counter() - started,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"native-{arch}-shard-{shard_index}.json"
    path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard-index", type=int, required=True)
    parser.add_argument("--arch", choices=("x86_64", "aarch64"), required=True)
    parser.add_argument("--library", type=Path, default=Path("build/libprojection_tile.so"))
    parser.add_argument("--output-dir", type=Path, default=Path("native-results"))
    args = parser.parse_args()
    run_worker(args.shard_index, args.arch, args.library, args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

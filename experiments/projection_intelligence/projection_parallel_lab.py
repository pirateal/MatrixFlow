#!/usr/bin/env python3
"""PIL-007: OpenMP C11 tile scaling at larger projection-field sizes."""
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

SHAPES = {
    16384: {"2d": (128, 128), "4d": (8, 8, 8, 32)},
    65536: {"2d": (256, 256), "4d": (16, 16, 16, 16)},
}
TILE_SIZES = (128, 512, 2048)
THREAD_COUNTS = (1, 2, 4)


class Complex32(ctypes.Structure):
    _fields_ = [("real", ctypes.c_float), ("imag", ctypes.c_float)]


Complex32Ptr = ctypes.POINTER(Complex32)


def _strides(shape: tuple[int, ...]) -> tuple[int, ...]:
    out = [1] * len(shape)
    for i in range(len(shape) - 2, -1, -1):
        out[i] = out[i + 1] * shape[i + 1]
    return tuple(out)


class NativeParallelKernel:
    def __init__(self, library_path: Path):
        self.library = ctypes.CDLL(str(library_path.resolve()))
        self.function = self.library.mf_projection_local_update_parallel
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
            ctypes.c_int,
        ]
        self.function.restype = ctypes.c_int

    def update(
        self,
        source: np.ndarray,
        destination: np.ndarray,
        factors: tuple[list[np.ndarray], list[np.ndarray]],
        axis: int,
        tile_size: int,
        threads: int,
    ) -> None:
        source = np.ascontiguousarray(source, dtype=np.complex64)
        if destination.shape != source.shape or destination.dtype != np.complex64:
            raise ValueError("destination shape/dtype mismatch")
        shape = tuple(int(x) for x in source.shape)
        rank = len(shape)
        if rank not in (2, 3, 4, 6):
            raise ValueError("unsupported tensor rank")
        dims = (ctypes.c_int64 * rank)(*shape)
        strides = (ctypes.c_int64 * rank)(*_strides(shape))
        left_vectors, right_vectors = factors
        left_ptrs = (Complex32Ptr * rank)()
        right_ptrs = (Complex32Ptr * rank)()
        keepalive = []
        for axis_index in range(rank):
            left = np.ascontiguousarray(left_vectors[axis_index], dtype=np.complex64)
            right = np.ascontiguousarray(right_vectors[axis_index], dtype=np.complex64)
            left_ptrs[axis_index] = left.ctypes.data_as(Complex32Ptr)
            right_ptrs[axis_index] = right.ctypes.data_as(Complex32Ptr)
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
            int(threads),
        )
        if status != 0:
            raise RuntimeError(f"OpenMP local update returned status {status}")


def native_feedback(
    kernel: NativeParallelKernel,
    field: np.ndarray,
    factors: tuple[list[np.ndarray], list[np.ndarray]],
    axis: int,
    tile_size: int,
    threads: int,
    iterations: int = 2,
) -> np.ndarray:
    state = np.ascontiguousarray(field, dtype=np.complex64)
    for _ in range(iterations):
        destination = np.empty_like(state)
        kernel.update(state, destination, factors, axis, tile_size, threads)
        state = np.ascontiguousarray(phase_projection(destination), dtype=np.complex64)
    return state


def _median_time(call, repeats: int) -> tuple[object, float]:
    timings = []
    output = None
    for _ in range(repeats):
        start = time.perf_counter()
        output = call()
        timings.append(time.perf_counter() - start)
    return output, float(np.median(timings))


def run_worker(shard_index: int, arch: str, library_path: Path,
               output_dir: Path) -> dict:
    if shard_index not in (0, 1):
        raise ValueError("shard_index must be 0 or 1")
    dimension = 16384 if shard_index == 0 else 65536
    seed = 20270207 + shard_index * 7001
    rng = np.random.default_rng(seed)
    kernel = NativeParallelKernel(library_path)
    started = time.perf_counter()
    results = []

    for topology, shape in SHAPES[dimension].items():
        local_rng = np.random.default_rng(seed + dimension + len(topology) * 43)
        field = phase_code(local_rng, shape)
        factors = make_factorized_feedback_factors(local_rng, shape)[0]
        axis = 0

        reference, reference_seconds = _median_time(
            lambda: axis_local_factorized_feedback(field, factors, axis, iterations=2),
            repeats=5,
        )

        rows = []
        for tile_size in TILE_SIZES:
            for threads in THREAD_COUNTS:
                source = np.ascontiguousarray(field, dtype=np.complex64)
                destination = np.empty_like(source)

                _, local_seconds = _median_time(
                    lambda: kernel.update(
                        source, destination, factors, axis, tile_size, threads
                    ),
                    repeats=7,
                )

                output, full_seconds = _median_time(
                    lambda: native_feedback(
                        kernel, field, factors, axis, tile_size, threads, iterations=2
                    ),
                    repeats=5,
                )
                relative_error = float(
                    np.linalg.norm(output - reference)
                    / (np.linalg.norm(reference) + 1e-15)
                )
                rows.append({
                    "tile_size": tile_size,
                    "threads": threads,
                    "local_update_one_pass_median_seconds": local_seconds,
                    "end_to_end_two_pass_median_seconds": full_seconds,
                    "speed_ratio_vs_numpy_reference": reference_seconds / max(full_seconds, 1e-15),
                    "local_update_speedup_vs_single_thread": None,
                    "end_to_end_speedup_vs_single_thread": None,
                    "relative_output_error": relative_error,
                    "dynamic_mask_arrays_bytes": 0,
                    "dynamic_index_neighbour_arrays_bytes": 0,
                })

        for row in rows:
            peers = [x for x in rows if x["tile_size"] == row["tile_size"] and x["threads"] == 1]
            if peers:
                row["local_update_speedup_vs_single_thread"] = (
                    peers[0]["local_update_one_pass_median_seconds"]
                    / row["local_update_one_pass_median_seconds"]
                )
                row["end_to_end_speedup_vs_single_thread"] = (
                    peers[0]["end_to_end_two_pass_median_seconds"]
                    / row["end_to_end_two_pass_median_seconds"]
                )

        factor_bytes = int(sum(x.nbytes for pair in factors for x in pair))
        expanded_bytes = int(2 * dimension * np.dtype(np.complex64).itemsize)
        results.append({
            "dimension": dimension,
            "topology": topology,
            "shape": list(shape),
            "tensor_rank": len(shape),
            "reference": {
                "implementation": "vectorised NumPy full-mask local feedback + NumPy phase projection",
                "median_seconds": reference_seconds,
            },
            "persistent_factor_bytes": factor_bytes,
            "expanded_mask_pair_bytes": expanded_bytes,
            "native_parallel": rows,
        })

    report = {
        "schema": "matrixflow-projection-parallel-tile-pil007-v1",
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
            "compiler": "C11 + OpenMP, compiled locally on each runner with -O3 -march=native",
            "field_sizes": [dimension],
            "topologies": ["2d", "4d"],
            "tile_sizes": list(TILE_SIZES),
            "thread_counts": list(THREAD_COUNTS),
            "local_stage": "single native C/OpenMP neighbour-update pass, excludes FFT",
            "end_to_end": "two local native passes plus NumPy phase-manifold FFT after each pass",
            "timing_repeats": {"local_pass": 7, "end_to_end": 5, "reference": 5},
            "not_physical_optics": True,
        },
        "results": results,
        "elapsed_seconds": time.perf_counter() - started,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"parallel-{arch}-shard-{shard_index}.json"
    path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard-index", type=int, required=True)
    parser.add_argument("--arch", choices=("x86_64", "aarch64"), required=True)
    parser.add_argument("--library", type=Path, default=Path("build/libprojection_tile_parallel.so"))
    parser.add_argument("--output-dir", type=Path, default=Path("parallel-results"))
    args = parser.parse_args()
    run_worker(args.shard_index, args.arch, args.library, args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

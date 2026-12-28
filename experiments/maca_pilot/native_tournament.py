#!/usr/bin/env python3
"""Compile and benchmark a fixed, portable native CPU kernel on this runner."""
import argparse
import ctypes
import json
import os
import platform
import shutil
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

TILES = (16, 32, 64)
M, K, N = 384, 256, 320
REPEATS = 9


def stats(values):
    med = statistics.median(values)
    return {
        "median_ms": med,
        "mad_ms": statistics.median(abs(x - med) for x in values),
        "min_ms": min(values),
        "max_ms": max(values),
        "samples_ms": values,
    }


def measure(fn):
    fn()
    vals = []
    for _ in range(REPEATS):
        t0 = time.perf_counter_ns()
        fn()
        vals.append((time.perf_counter_ns() - t0) / 1e6)
    return stats(vals)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="experiments/maca_pilot/native_matmul.cpp")
    ap.add_argument("--hardware", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    compiler = shutil.which("g++") or shutil.which("clang++")
    if not compiler:
        raise SystemExit("No C++ compiler found")
    source = Path(args.source).resolve()
    with tempfile.TemporaryDirectory(prefix="maca-native-") as tmp:
        library = Path(tmp) / "libmaca_native.so"
        command = [compiler, "-O3", "-std=c++17", "-fPIC", "-shared",
                   "-march=native", str(source), "-o", str(library)]
        built = subprocess.run(command, capture_output=True, text=True)
        if built.returncode:
            raise SystemExit("Native compile failed:\n" + built.stderr)
        lib = ctypes.CDLL(str(library))
        kernel = lib.mf_matmul_i8_i32
        i8p = np.ctypeslib.ndpointer(dtype=np.int8, flags="C_CONTIGUOUS")
        i32p = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
        kernel.argtypes = [i8p, i8p, i32p, ctypes.c_int, ctypes.c_int,
                           ctypes.c_int, ctypes.c_int]
        kernel.restype = None

        rng = np.random.default_rng(20261228)
        a = rng.integers(-8, 8, size=(M, K), dtype=np.int8)
        b = rng.integers(-8, 8, size=(K, N), dtype=np.int8)
        reference = a.astype(np.int32) @ b.astype(np.int32)
        results = []
        for tile in TILES:
            out = np.empty((M, N), dtype=np.int32)
            fn = lambda tile=tile, out=out: kernel(a, b, out, M, N, K, tile)
            fn()
            exact = bool(np.array_equal(reference, out))
            if not exact:
                raise SystemExit(f"Tile {tile} failed exact int32 equality")
            results.append({"tile": tile, "correct": exact, **measure(fn)})

        # Convert once outside the timed region and reuse an output buffer.
        # This compares native int8 accumulation against NumPy int32 GEMM
        # without charging NumPy for input casts on every measured iteration.
        a32 = a.astype(np.int32)
        b32 = b.astype(np.int32)
        dense_out = np.empty((M, N), dtype=np.int32)
        dense_fn = lambda: np.matmul(a32, b32, out=dense_out)
        dense = measure(dense_fn)
        winner = min(results, key=lambda x: x["median_ms"])
        ratio = (winner["median_ms"] / dense["median_ms"] - 1.0) * 100.0
        with open(args.hardware, encoding="utf-8") as f:
            hardware = json.load(f)
        report = {
            "schema_version": 1,
            "kernel": "fixed_c++17_tiled_int8_to_int32",
            "compiler": compiler,
            "compile_flags": ["-O3", "-std=c++17", "-fPIC", "-shared", "-march=native"],
            "workload": {"a_shape": [M, K], "b_shape": [K, N],
                         "input_dtype": "int8", "accumulator_dtype": "int32",
                         "seed": 20261228, "repeats": REPEATS,
                         "numpy_version": np.__version__,
                         "python_version": platform.python_version()},
            "hardware_profile": hardware,
            "correct": True,
            "baseline_method": "NumPy int32 matmul; int8-to-int32 conversion excluded from timing; reusable output buffer",
            "dense_numpy": dense,
            "candidates": results,
            "winner_tile": winner["tile"],
            "winner_median_ms": winner["median_ms"],
            "winner_vs_dense_percent": ratio,
            "interpretation": "Negative means native kernel faster. Single-runner result is exploratory; compare across independent hosts and repeat before claiming general acceleration."
        }
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

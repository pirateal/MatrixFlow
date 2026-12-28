#!/usr/bin/env python3
"""Cache-aware INT8, row-packed FP4 and 4D-lattice FP4 tournament."""
import argparse
import ctypes
import json
import platform
import shutil
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

TILES = (16, 32, 64)
REPEATS = 7
SHAPES = (
    ("tiny_l1_candidate", 32, 32, 32),
    ("medium_l2_candidate", 128, 128, 128),
    ("previous_reference", 384, 256, 320),
    ("large_llc_candidate", 768, 768, 768),
)


def stats(values):
    med = statistics.median(values)
    return {"median_ms": med,
            "mad_ms": statistics.median(abs(x-med) for x in values),
            "min_ms": min(values), "max_ms": max(values), "samples_ms": values}


def measure(fn):
    fn()
    values = []
    for _ in range(REPEATS):
        start = time.perf_counter_ns()
        fn()
        values.append((time.perf_counter_ns()-start)/1e6)
    return stats(values)


def pack_values_signed4(values):
    flat = (values.reshape(-1).astype(np.int16) & 0x0f).astype(np.uint8)
    if flat.size % 2:
        flat = np.pad(flat, (0, 1))
    return np.ascontiguousarray(flat[0::2] | (flat[1::2] << 4))


def pack_signed4(matrix):
    return pack_values_signed4(matrix)


def pack_lattice4d(matrix, tile):
    """Pack [block_row, block_col, local_row, local_col] FP4 tiles."""
    rows, cols = matrix.shape
    if rows % tile or cols % tile:
        raise ValueError("4D lattice layout requires dimensions divisible by tile")
    blocks = []
    for block_row in range(rows // tile):
        for block_col in range(cols // tile):
            block = matrix[block_row*tile:(block_row+1)*tile,
                           block_col*tile:(block_col+1)*tile]
            blocks.append(pack_values_signed4(block))
    return np.ascontiguousarray(np.concatenate(blocks))


def parse_cache_size(value):
    try:
        value = value.strip().upper()
        multiplier = 1024 if value.endswith("K") else 1024**2 if value.endswith("M") else 1
        return int(value[:-1] if value.endswith(("K", "M")) else value) * multiplier
    except Exception:
        return None


def cache_capacities(hardware):
    capacities = {"L1_data": None, "L2": None, "L3": None}
    for entry in hardware.get("cpu", {}).get("cache", []):
        level, kind = entry.get("level"), entry.get("type", "").lower()
        size = parse_cache_size(entry.get("size", ""))
        if level == "1" and kind == "data":
            capacities["L1_data"] = size
        elif level == "2" and kind == "unified":
            capacities["L2"] = size
        elif level == "3" and kind == "unified":
            capacities["L3"] = size
    return capacities


def cache_fit(working_set, capacities):
    for name in ("L1_data", "L2", "L3"):
        capacity = capacities.get(name)
        if capacity and working_set <= capacity:
            return name
    return "beyond_reported_L3_or_unknown"


def bind_kernels(library):
    i8 = library.mf_matmul_i8_i32
    row_fp4 = library.mf_matmul_i4_packed_i32
    lattice_fp4 = library.mf_matmul_i4_lattice4d_i32
    i8p = np.ctypeslib.ndpointer(dtype=np.int8, flags="C_CONTIGUOUS")
    u8p = np.ctypeslib.ndpointer(dtype=np.uint8, flags="C_CONTIGUOUS")
    i32p = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
    signature = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    i8.argtypes = [i8p, i8p, i32p, *signature]
    row_fp4.argtypes = [u8p, u8p, i32p, *signature]
    lattice_fp4.argtypes = [u8p, u8p, i32p, *signature]
    i8.restype = row_fp4.restype = lattice_fp4.restype = None
    return i8, row_fp4, lattice_fp4


def benchmark_shape(name, m, k, n, index, kernels, capacities, candidate_tiles):
    i8_kernel, row_fp4_kernel, lattice_fp4_kernel = kernels
    rng = np.random.default_rng(20261228 + index)
    a = rng.integers(-8, 8, size=(m, k), dtype=np.int8)
    b = rng.integers(-8, 8, size=(k, n), dtype=np.int8)
    reference = a.astype(np.int32) @ b.astype(np.int32)
    packed_a, packed_b = pack_signed4(a), pack_signed4(b)
    int8_candidates, row_fp4_candidates, lattice_candidates = [], [], []

    for tile in TILES:
        out8 = np.empty((m, n), dtype=np.int32)
        fn8 = lambda tile=tile, out=out8: i8_kernel(a, b, out, m, n, k, tile)
        fn8()
        if not np.array_equal(reference, out8):
            raise SystemExit(f"{name}: INT8 tile {tile} failed exact equality")
        int8_candidates.append({"tile": tile, "correct": True, **measure(fn8)})

        out4 = np.empty((m, n), dtype=np.int32)
        fn4 = lambda tile=tile, out=out4: row_fp4_kernel(packed_a, packed_b, out, m, n, k, tile)
        fn4()
        if not np.array_equal(reference, out4):
            raise SystemExit(f"{name}: row-packed FP4 tile {tile} failed exact equality")
        row_fp4_candidates.append({"tile": tile, "correct": True, **measure(fn4)})

    # 4D tile blocks are stored as [outer row, outer column, local row, local column].
    lattice_tiles = [tile for tile in TILES if m % tile == 0 and k % tile == 0 and n % tile == 0]
    lattice_inputs = {}
    for tile in lattice_tiles:
        la, lb = pack_lattice4d(a, tile), pack_lattice4d(b, tile)
        lattice_inputs[tile] = (la, lb)
        out = np.empty((m, n), dtype=np.int32)
        fn = lambda tile=tile, la=la, lb=lb, out=out: lattice_fp4_kernel(
            la, lb, out, m, n, k, tile)
        fn()
        if not np.array_equal(reference, out):
            raise SystemExit(f"{name}: 4D lattice FP4 tile {tile} failed exact equality")
        lattice_candidates.append({"tile": tile, "correct": True, **measure(fn)})

    # Convert once outside timing; reuse output for the NumPy int32 baseline.
    a32, b32 = a.astype(np.int32), b.astype(np.int32)
    dense_out = np.empty((m, n), dtype=np.int32)
    dense = measure(lambda: np.matmul(a32, b32, out=dense_out))
    win8 = min(int8_candidates, key=lambda x: x["median_ms"])
    win_row = min(row_fp4_candidates, key=lambda x: x["median_ms"])
    win_lattice = min(lattice_candidates, key=lambda x: x["median_ms"])
    input_i8 = int(a.nbytes + b.nbytes)
    input_fp4 = int(packed_a.nbytes + packed_b.nbytes)
    first_lattice_pair = next(iter(lattice_inputs.values()), None)
    lattice_bytes = int(sum(x.nbytes for x in first_lattice_pair)) if first_lattice_pair else 0
    output_bytes = int(m * n * np.dtype(np.int32).itemsize)
    work_i8 = input_i8 + output_bytes
    work_fp4 = input_fp4 + output_bytes
    proposed_tile = candidate_tiles.get(name, 64)
    proposed_int8 = next(x for x in int8_candidates if x["tile"] == proposed_tile)
    proposed_row = next(x for x in row_fp4_candidates if x["tile"] == proposed_tile)
    proposed_lattice = next((x for x in lattice_candidates if x["tile"] == proposed_tile), None)

    return {
        "name": name, "shape": {"m": m, "k": k, "n": n},
        "multiply_accumulate_count": int(m * n * k),
        "ai_proposal": {
            "tile": proposed_tile,
            "matched_int8_winner": proposed_tile == win8["tile"],
            "matched_row_fp4_winner": proposed_tile == win_row["tile"],
            "matched_lattice4d_winner": (proposed_tile == win_lattice["tile"]) if proposed_lattice else None,
            "lattice4d_supported": proposed_lattice is not None,
            "int8_median_ms": proposed_int8["median_ms"],
            "row_fp4_median_ms": proposed_row["median_ms"],
            "lattice4d_median_ms": proposed_lattice["median_ms"] if proposed_lattice else None
        },
        "working_set_bytes": {
            "int8_inputs_plus_int32_output": work_i8,
            "row_fp4_inputs_plus_int32_output": work_fp4,
            "int8_cache_fit_estimate": cache_fit(work_i8, capacities),
            "fp4_cache_fit_estimate": cache_fit(work_fp4, capacities)
        },
        "dense_numpy_int32": dense,
        "int8": {
            "candidates": int8_candidates, "winner_tile": win8["tile"],
            "winner_median_ms": win8["median_ms"],
            "winner_vs_dense_percent": (win8["median_ms"]/dense["median_ms"]-1)*100
        },
        "fp4_row_major": {
            "candidates": row_fp4_candidates, "winner_tile": win_row["tile"],
            "winner_median_ms": win_row["median_ms"],
            "winner_vs_dense_percent": (win_row["median_ms"]/dense["median_ms"]-1)*100,
            "winner_vs_int8_percent": (win_row["median_ms"]/win8["median_ms"]-1)*100,
            "input_bytes": {
                "int8_a_and_b": input_i8, "packed_fp4_a_and_b": input_fp4,
                "storage_reduction_percent": (1-input_fp4/input_i8)*100
            }
        },
        "fp4_lattice4d": {
            "layout": "[outer_block_row, outer_block_col, local_row, local_col]",
            "candidates": lattice_candidates, "winner_tile": win_lattice["tile"],
            "winner_median_ms": win_lattice["median_ms"],
            "winner_vs_dense_percent": (win_lattice["median_ms"]/dense["median_ms"]-1)*100,
            "winner_vs_int8_percent": (win_lattice["median_ms"]/win8["median_ms"]-1)*100,
            "winner_vs_row_major_percent": (win_lattice["median_ms"]/win_row["median_ms"]-1)*100,
            "input_bytes": {
                "int8_a_and_b": input_i8,
                "lattice_fp4_a_and_b": lattice_bytes,
                "storage_reduction_percent": (1-lattice_bytes/input_i8)*100
            }
        }
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="experiments/maca_pilot/native_matmul.cpp")
    parser.add_argument("--hardware", required=True)
    parser.add_argument("--candidate")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    compiler = shutil.which("g++") or shutil.which("clang++")
    if not compiler:
        raise SystemExit("No C++ compiler found")
    with open(args.hardware, encoding="utf-8") as handle:
        hardware = json.load(handle)
    capacities = cache_capacities(hardware)
    proposal = {}
    if args.candidate:
        with open(args.candidate, encoding="utf-8") as handle:
            proposal = json.load(handle)
    proposed_tiles = {}
    for name, _, _, _ in SHAPES:
        value = proposal.get("candidate_tiles", {}).get(name, 64)
        try:
            value = int(value)
        except Exception:
            value = 64
        proposed_tiles[name] = value if value in TILES else 64

    with tempfile.TemporaryDirectory(prefix="maca-cache-") as temp:
        library_path = Path(temp) / "libmaca_native.so"
        command = [compiler, "-O3", "-std=c++17", "-fPIC", "-shared",
                   "-march=native", str(Path(args.source).resolve()), "-o", str(library_path)]
        build = subprocess.run(command, capture_output=True, text=True)
        if build.returncode:
            raise SystemExit("Native compile failed:\\n" + build.stderr)
        library = ctypes.CDLL(str(library_path))
        kernels = bind_kernels(library)
        workloads = [
            benchmark_shape(name, m, k, n, i, kernels, capacities, proposed_tiles)
            for i, (name, m, k, n) in enumerate(SHAPES)
        ]

    report = {
        "schema_version": 4,
        "kernel_family": "matrixflow_4d_lattice_fp4_vs_row_packed_fp4_and_int8",
        "compiler": compiler,
        "compile_flags": ["-O3", "-std=c++17", "-fPIC", "-shared", "-march=native"],
        "repeats_per_candidate": REPEATS,
        "tile_candidates": list(TILES),
        "hardware_profile": hardware,
        "cache_capacities_bytes": capacities,
        "ai_proposal": {
            "source": proposal.get("proposal_source", "bounded-fallback"),
            "reason": proposal.get("reason", "No native tile proposal supplied"),
            "hardware_source": proposal.get("hardware_source", {}),
            "candidate_tiles": proposed_tiles
        },
        "all_exact": all(
            all(x["correct"] for x in w["int8"]["candidates"] +
                w["fp4_row_major"]["candidates"] + w["fp4_lattice4d"]["candidates"])
            for w in workloads
        ),
        "baseline_method": "NumPy int32 matmul; conversion excluded from timing; reusable output buffer",
        "workloads": workloads,
        "interpretation": "4D lattice layout is [outer block row, outer block column, local row, local column]. Cache-fit labels are estimates, not proof of residency. FP4 timings include tile-local nibble decoding. Single-runner timings are exploratory."
    }
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

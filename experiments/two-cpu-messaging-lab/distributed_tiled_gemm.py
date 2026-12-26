#!/usr/bin/env python3
"""Deterministic 2D output-tiled CPU GEMM for MatrixFlow."""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

PROTOCOL = "MF-2D-TILED-GEMM-v1"


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def write_envelope(path, payload):
    checksum = digest(payload)
    Path(path).write_text(
        json.dumps({"payload": payload, "sha256": checksum}, indent=2) + "\n"
    )
    return checksum


def read_envelope(path):
    envelope = json.loads(Path(path).read_text())
    if not isinstance(envelope, dict) or "payload" not in envelope or "sha256" not in envelope:
        raise ValueError(f"{path}: malformed envelope")
    actual = digest(envelope["payload"])
    if actual != envelope["sha256"]:
        raise ValueError(f"{path}: SHA-256 mismatch")
    return envelope["payload"], actual


def load_input(path):
    payload, checksum = read_envelope(path)
    if payload.get("protocol") != PROTOCOL:
        raise ValueError("unsupported input protocol")
    n = int(payload["size"])
    tile_size = int(payload["tile_size"])
    a = np.asarray(payload["A"], dtype=np.int64)
    b = np.asarray(payload["B"], dtype=np.int64)
    reference = np.asarray(payload["reference"], dtype=np.int64)
    if tile_size < 1 or a.shape != (n, n) or b.shape != (n, n) or reference.shape != (n, n):
        raise ValueError("invalid input matrix/tile dimensions")
    if np.any(a < 0) or np.any(a > 15) or np.any(b < 0) or np.any(b > 15):
        raise ValueError("operands outside unsigned FP4-like range 0..15")
    return payload, checksum, a, b, reference


def tile_bounds(n, tile_size, tile_row, tile_col):
    row_start = tile_row * tile_size
    col_start = tile_col * tile_size
    row_stop = min(row_start + tile_size, n)
    col_stop = min(col_start + tile_size, n)
    return row_start, row_stop, col_start, col_stop


def prepare(args):
    rng = np.random.default_rng(args.seed)
    a = rng.integers(0, 16, (args.size, args.size), dtype=np.int16)
    b = rng.integers(0, 16, (args.size, args.size), dtype=np.int16)
    started = time.perf_counter()
    reference = a.astype(np.int64) @ b.astype(np.int64)
    serial_seconds = time.perf_counter() - started
    payload = {
        "protocol": PROTOCOL,
        "operation": "C = A @ B using 2D output tiles and K-axis accumulation",
        "size": args.size,
        "tile_size": args.tile_size,
        "seed": args.seed,
        "operand_encoding": "unsigned 4-bit-like values 0..15",
        "accumulator": "int64 exact accumulation",
        "A": a.astype(int).tolist(),
        "B": b.astype(int).tolist(),
        "reference": reference.astype(int).tolist(),
        "serial_reference_seconds": round(serial_seconds, 8),
    }
    checksum = write_envelope(args.output, payload)
    grid = math.ceil(args.size / args.tile_size)
    print(json.dumps({
        "status": "prepared",
        "matrix_shape": [args.size, args.size],
        "tile_shape": [args.tile_size, args.tile_size],
        "tile_grid": [grid, grid],
        "output_tiles": grid * grid,
        "serial_reference_seconds": round(serial_seconds, 8),
        "input_sha256": checksum,
    }, indent=2))


def worker(args):
    payload, input_checksum, a, b, _ = load_input(args.input)
    n, tile_size = a.shape[0], int(payload["tile_size"])
    grid = math.ceil(n / tile_size)
    if args.workers < 1 or not 0 <= args.worker_index < args.workers:
        raise ValueError("invalid worker index/count")
    tiles = []
    started = time.perf_counter()
    for tile_row in range(grid):
        for tile_col in range(grid):
            tile_index = tile_row * grid + tile_col
            if tile_index % args.workers != args.worker_index:
                continue
            r0, r1, c0, c1 = tile_bounds(n, tile_size, tile_row, tile_col)
            result_tile = np.zeros((r1 - r0, c1 - c0), dtype=np.int64)
            # Each worker accumulates across K-axis tiles; only the output tile is owned.
            for k0 in range(0, n, tile_size):
                k1 = min(k0 + tile_size, n)
                result_tile += a[r0:r1, k0:k1] @ b[k0:k1, c0:c1]
            tile_payload = {
                "tile_index": tile_index,
                "tile_row": tile_row,
                "tile_col": tile_col,
                "bounds": [r0, r1, c0, c1],
                "shape": list(result_tile.shape),
                "values": result_tile.astype(int).tolist(),
            }
            tile_payload["tile_sha256"] = digest(tile_payload)
            tiles.append(tile_payload)
    elapsed = time.perf_counter() - started
    total_macs = sum(
        (tile["bounds"][1] - tile["bounds"][0])
        * (tile["bounds"][3] - tile["bounds"][2]) * n
        for tile in tiles
    )
    output = {
        "protocol": PROTOCOL,
        "worker_index": args.worker_index,
        "worker_name": args.worker_name,
        "workers": args.workers,
        "input_sha256": input_checksum,
        "matrix_shape": [n, n],
        "tile_size": tile_size,
        "tile_grid": [grid, grid],
        "tiles": tiles,
        "tile_count": len(tiles),
        "multiply_accumulate_count": total_macs,
        "compute_seconds": round(elapsed, 8),
    }
    checksum = write_envelope(args.output, output)
    print(json.dumps({
        "status": "worker-computed",
        "worker": args.worker_name,
        "tile_count": len(tiles),
        "tile_indices": [tile["tile_index"] for tile in tiles],
        "multiply_accumulate_count": total_macs,
        "compute_seconds": round(elapsed, 8),
        "worker_result_sha256": checksum,
    }, indent=2))


def aggregate(args):
    payload, input_checksum, a, b, reference = load_input(args.input)
    n, tile_size = a.shape[0], int(payload["tile_size"])
    grid = math.ceil(n / tile_size)
    paths = sorted(glob.glob(args.results_glob))
    if len(paths) != args.workers:
        raise ValueError(f"expected {args.workers} worker result files, found {len(paths)}")
    output = np.zeros((n, n), dtype=np.int64)
    coverage = np.zeros((grid, grid), dtype=np.int8)
    seen_workers = set()
    worker_stats = []
    for path in paths:
        result, result_checksum = read_envelope(path)
        if result.get("protocol") != PROTOCOL or result.get("input_sha256") != input_checksum:
            raise ValueError(f"{path}: protocol/input checksum mismatch")
        worker_index = int(result["worker_index"])
        if worker_index in seen_workers:
            raise ValueError(f"duplicate worker index {worker_index}")
        seen_workers.add(worker_index)
        if int(result.get("workers", -1)) != args.workers:
            raise ValueError(f"{path}: worker-count metadata mismatch")
        if result.get("matrix_shape") != [n, n] or int(result.get("tile_size", -1)) != tile_size:
            raise ValueError(f"{path}: matrix/tile metadata mismatch")
        expected_tiles = [
            tile_row * grid + tile_col
            for tile_row in range(grid)
            for tile_col in range(grid)
            if (tile_row * grid + tile_col) % args.workers == worker_index
        ]
        actual_tiles = []
        worker_macs = 0
        for tile in result.get("tiles", []):
            tile_index = int(tile["tile_index"])
            if tile_index in actual_tiles or tile_index % args.workers != worker_index:
                raise ValueError(f"{path}: duplicate or misassigned tile {tile_index}")
            actual_tiles.append(tile_index)
            tile_row, tile_col = divmod(tile_index, grid)
            r0, r1, c0, c1 = tile_bounds(n, tile_size, tile_row, tile_col)
            expected_bounds = [r0, r1, c0, c1]
            if tile.get("bounds") != expected_bounds:
                raise ValueError(f"{path}: tile {tile_index} has invalid bounds")
            tile_values = {
                "tile_index": tile_index,
                "tile_row": tile_row,
                "tile_col": tile_col,
                "bounds": expected_bounds,
                "shape": [r1 - r0, c1 - c0],
                "values": tile["values"],
            }
            if tile.get("shape") != tile_values["shape"]:
                raise ValueError(f"{path}: tile {tile_index} shape mismatch")
            if digest(tile_values) != tile.get("tile_sha256"):
                raise ValueError(f"{path}: tile {tile_index} checksum mismatch")
            tile_array = np.asarray(tile["values"], dtype=np.int64)
            if tile_array.shape != tuple(tile_values["shape"]):
                raise ValueError(f"{path}: tile {tile_index} value dimensions mismatch")
            if coverage[tile_row, tile_col]:
                raise ValueError(f"tile {tile_index} was assigned more than once")
            output[r0:r1, c0:c1] = tile_array
            coverage[tile_row, tile_col] += 1
            worker_macs += (r1 - r0) * (c1 - c0) * n
        if sorted(actual_tiles) != expected_tiles:
            raise ValueError(f"{path}: missing or unexpected output tile assignments")
        if int(result.get("tile_count", -1)) != len(expected_tiles):
            raise ValueError(f"{path}: tile count metadata mismatch")
        if int(result.get("multiply_accumulate_count", -1)) != worker_macs:
            raise ValueError(f"{path}: worker operation count mismatch")
        worker_stats.append({
            "worker_index": worker_index,
            "worker_name": result.get("worker_name"),
            "tile_count": len(actual_tiles),
            "multiply_accumulate_count": worker_macs,
            "compute_seconds": float(result["compute_seconds"]),
            "result_sha256": result_checksum,
        })
    if seen_workers != set(range(args.workers)):
        raise ValueError("worker set incomplete")
    if not np.all(coverage == 1):
        raise ValueError("2D tile coverage has gaps or overlaps")
    if not np.array_equal(a @ b, reference):
        raise ValueError("serial reference failed independent recomputation")
    if not np.array_equal(output, reference):
        mismatch = np.argwhere(output != reference)
        raise ValueError(f"distributed tiled GEMM mismatch at {mismatch[0].tolist()}")
    worker_stats.sort(key=lambda row: row["worker_index"])
    macs = n * n * n
    report = {
        "status": "passed",
        "protocol": PROTOCOL,
        "operation": "C = A @ B via distributed 2D output tiles",
        "matrix_shape": [n, n],
        "tile_shape": [tile_size, tile_size],
        "tile_grid": [grid, grid],
        "output_tile_count": grid * grid,
        "workers": args.workers,
        "tiles_verified_exactly_once": int(np.sum(coverage)),
        "edge_tiles_supported": (n % tile_size) != 0,
        "operand_range": [0, 15],
        "accumulator": "int64 exact accumulation",
        "multiply_accumulate_count": macs,
        "two_flop_convention_operations": 2 * macs,
        "serial_reference_match": True,
        "all_tiles_covered_exactly_once": True,
        "input_sha256": input_checksum,
        "result_sha256": digest(output.astype(int).tolist()),
        "serial_reference_seconds": float(payload["serial_reference_seconds"]),
        "worker_stats": worker_stats,
        "timing_note": "Different hosted machines and artifact transfer are involved; no speedup claim is made.",
    }
    Path(args.output).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("prepare")
    p.add_argument("--size", type=int, default=70)
    p.add_argument("--tile-size", type=int, default=16)
    p.add_argument("--seed", type=int, default=20261226)
    p.add_argument("--output", default="tiled-input.json")
    p.set_defaults(func=prepare)
    p = commands.add_parser("worker")
    p.add_argument("--input", required=True)
    p.add_argument("--worker-index", type=int, required=True)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--worker-name", default=None)
    p.add_argument("--output", required=True)
    p.set_defaults(func=worker)
    p = commands.add_parser("aggregate")
    p.add_argument("--input", required=True)
    p.add_argument("--results-glob", required=True)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--output", default="tiled-gemm-report.json")
    p.set_defaults(func=aggregate)
    args = parser.parse_args()
    if args.command == "prepare" and (args.size < 2 or args.tile_size < 1):
        parser.error("--size must be at least 2 and --tile-size at least 1")
    if args.command == "worker" and not args.worker_name:
        args.worker_name = f"cpu-worker-{args.worker_index}"
    try:
        args.func(args)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""MatrixFlow Distributed Lattice Memory Engine: persistent per-worker tile cache."""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
import os
import platform
import resource
import sys
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np

PROTOCOL = "MF-DLME-v1"
OPERATIONS = ("base", "shift_a", "shift_b")


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")


def checksum(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def write_envelope(path, payload):
    value = checksum(payload)
    Path(path).write_text(json.dumps({"payload": payload, "sha256": value}, indent=2) + "\n")
    return value


def read_envelope(path):
    envelope = json.loads(Path(path).read_text())
    if not isinstance(envelope, dict) or "payload" not in envelope or "sha256" not in envelope:
        raise ValueError(f"{path}: malformed envelope")
    value = checksum(envelope["payload"])
    if value != envelope["sha256"]:
        raise ValueError(f"{path}: envelope checksum mismatch")
    return envelope["payload"], value


def make_references(a, b):
    identity = np.eye(a.shape[0], dtype=np.int64)
    return {
        "base": a @ b,
        "shift_a": (a + identity) @ b,
        "shift_b": a @ (b + identity),
    }


def prepare(args):
    rng = np.random.default_rng(args.seed)
    a = rng.integers(0, 16, (args.size, args.size), dtype=np.int16).astype(np.int64)
    b = rng.integers(0, 16, (args.size, args.size), dtype=np.int16).astype(np.int64)
    started = time.perf_counter()
    references = make_references(a, b)
    serial_seconds = time.perf_counter() - started
    payload = {
        "protocol": PROTOCOL,
        "operation_set": list(OPERATIONS),
        "size": args.size,
        "tile_size": args.tile_size,
        "seed": args.seed,
        "operand_encoding": "unsigned 4-bit-like source nodes 0..15",
        "accumulator": "int64 exact accumulation",
        "A": a.astype(int).tolist(),
        "B": b.astype(int).tolist(),
        "references": {name: matrix.astype(int).tolist() for name, matrix in references.items()},
        "serial_reference_seconds_all_operations": round(serial_seconds, 8),
    }
    value = write_envelope(args.output, payload)
    grid = math.ceil(args.size / args.tile_size)
    print(json.dumps({
        "status": "prepared",
        "matrix_shape": [args.size, args.size],
        "tile_shape": [args.tile_size, args.tile_size],
        "tile_grid": [grid, grid],
        "output_tiles_per_operation": grid * grid,
        "operations": list(OPERATIONS),
        "input_sha256": value,
    }, indent=2))


def bounds(n, tile_size, tile_row, tile_col):
    r0, c0 = tile_row * tile_size, tile_col * tile_size
    return r0, min(r0 + tile_size, n), c0, min(c0 + tile_size, n)


class LatticeTileCache:
    """A bounded worker-local cache of immutable matrix tiles."""

    def __init__(self, a, b, tile_size, capacity):
        if capacity < 1:
            raise ValueError("cache capacity must be at least one tile")
        self.sources = {"A": a, "B": b}
        self.tile_size = tile_size
        self.capacity = capacity
        self.items = OrderedDict()
        self.hits = 0
        self.misses = 0
        self.evictions = 0
        self.bytes_loaded = 0

    def get(self, matrix_name, tile_row, tile_col):
        key = (matrix_name, tile_row, tile_col)
        if key in self.items:
            self.hits += 1
            self.items.move_to_end(key)
            return self.items[key]
        self.misses += 1
        source = self.sources[matrix_name]
        r0, r1, c0, c1 = bounds(source.shape[0], self.tile_size, tile_row, tile_col)
        tile = np.array(source[r0:r1, c0:c1], dtype=np.int64, copy=True)
        if len(self.items) >= self.capacity:
            self.items.popitem(last=False)
            self.evictions += 1
        self.items[key] = tile
        self.bytes_loaded += int(tile.nbytes)
        return tile

    def stats(self):
        requests = self.hits + self.misses
        return {
            "cache_capacity_tiles": self.capacity,
            "resident_cache_tiles": len(self.items),
            "cache_hits": self.hits,
            "cache_misses": self.misses,
            "cache_evictions": self.evictions,
            "cache_hit_rate": round(self.hits / requests, 6) if requests else 0.0,
            "tile_bytes_loaded_into_cache": self.bytes_loaded,
            "resident_cache_bytes": sum(int(tile.nbytes) for tile in self.items.values()),
        }


def load_input(path):
    payload, value = read_envelope(path)
    if payload.get("protocol") != PROTOCOL:
        raise ValueError("unsupported input protocol")
    n, tile_size = int(payload["size"]), int(payload["tile_size"])
    if tile_size < 1:
        raise ValueError("tile size must be positive")
    a = np.asarray(payload["A"], dtype=np.int64)
    b = np.asarray(payload["B"], dtype=np.int64)
    if a.shape != (n, n) or b.shape != (n, n):
        raise ValueError("input matrix dimensions do not match metadata")
    if np.any(a < 0) or np.any(a > 15) or np.any(b < 0) or np.any(b > 15):
        raise ValueError("source operands contain values outside 0..15")
    refs = {name: np.asarray(payload["references"][name], dtype=np.int64) for name in OPERATIONS}
    if any(matrix.shape != (n, n) for matrix in refs.values()):
        raise ValueError("reference matrix dimensions mismatch")
    return payload, value, a, b, refs


def worker(args):
    payload, input_sha, a, b, _ = load_input(args.input)
    n, tile_size = a.shape[0], int(payload["tile_size"])
    grid = math.ceil(n / tile_size)
    if args.workers < 1 or not 0 <= args.worker_index < args.workers:
        raise ValueError("invalid worker index/count")
    cache = LatticeTileCache(a, b, tile_size, args.cache_tiles)
    output_tiles = []
    started = time.perf_counter()
    for operation in OPERATIONS:
        for tile_row in range(grid):
            for tile_col in range(grid):
                tile_index = tile_row * grid + tile_col
                if tile_index % args.workers != args.worker_index:
                    continue
                r0, r1, c0, c1 = bounds(n, tile_size, tile_row, tile_col)
                result_tile = np.zeros((r1 - r0, c1 - c0), dtype=np.int64)
                for k_tile in range(grid):
                    left = cache.get("A", tile_row, k_tile)
                    right = cache.get("B", k_tile, tile_col)
                    if operation == "shift_a" and tile_row == k_tile:
                        left = left + np.eye(left.shape[0], dtype=np.int64)
                    elif operation == "shift_b" and k_tile == tile_col:
                        right = right + np.eye(right.shape[0], dtype=np.int64)
                    result_tile += left @ right
                core = {
                    "operation": operation,
                    "tile_index": tile_index,
                    "tile_row": tile_row,
                    "tile_col": tile_col,
                    "bounds": [r0, r1, c0, c1],
                    "shape": list(result_tile.shape),
                    "values": result_tile.astype(int).tolist(),
                }
                output_tiles.append({**core, "tile_sha256": checksum(core)})
    compute_seconds = time.perf_counter() - started
    stats = cache.stats()
    macs = sum(
        (tile["bounds"][1] - tile["bounds"][0])
        * (tile["bounds"][3] - tile["bounds"][2]) * n
        for tile in output_tiles
    )
    payload_out = {
        "protocol": PROTOCOL,
        "worker_index": args.worker_index,
        "worker_name": args.worker_name,
        "worker_count": args.workers,
        "input_sha256": input_sha,
        "matrix_shape": [n, n],
        "tile_size": tile_size,
        "tile_grid": [grid, grid],
        "tiles": output_tiles,
        "output_tile_count": len(output_tiles),
        "multiply_accumulate_count": macs,
        "compute_seconds": round(compute_seconds, 8),
        "cache_stats": stats,
        "cpu_count_logical": os.cpu_count(),
        "platform": platform.platform(),
        "peak_rss_platform_units": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }
    output_sha = write_envelope(args.output, payload_out)
    print(json.dumps({
        "status": "worker-computed",
        "worker": args.worker_name,
        "operation_count": len(OPERATIONS),
        "output_tiles": len(output_tiles),
        "multiply_accumulate_count": macs,
        "compute_seconds": round(compute_seconds, 8),
        "cache_stats": stats,
        "worker_result_sha256": output_sha,
    }, indent=2))


def aggregate(args):
    payload, input_sha, a, b, references = load_input(args.input)
    n, tile_size = a.shape[0], int(payload["tile_size"])
    grid = math.ceil(n / tile_size)
    paths = sorted(glob.glob(args.results_glob))
    if len(paths) != args.workers:
        raise ValueError(f"expected {args.workers} worker result files, found {len(paths)}")
    results = {op: np.zeros((n, n), dtype=np.int64) for op in OPERATIONS}
    coverage = {op: np.zeros((grid, grid), dtype=np.int8) for op in OPERATIONS}
    seen_workers, worker_stats = set(), []
    expected_per_worker = sum(
        1 for _op in OPERATIONS for tile_index in range(grid * grid)
        if tile_index % args.workers == 0
    )
    for path in paths:
        result, result_sha = read_envelope(path)
        if result.get("protocol") != PROTOCOL or result.get("input_sha256") != input_sha:
            raise ValueError(f"{path}: protocol/input checksum mismatch")
        worker_index = int(result["worker_index"])
        if worker_index in seen_workers:
            raise ValueError(f"duplicate worker index {worker_index}")
        seen_workers.add(worker_index)
        if int(result.get("worker_count", -1)) != args.workers:
            raise ValueError(f"{path}: worker-count mismatch")
        if result.get("matrix_shape") != [n, n] or int(result.get("tile_size", -1)) != tile_size:
            raise ValueError(f"{path}: matrix/tile metadata mismatch")
        expected_indices = {
            (op, tile_index)
            for op in OPERATIONS
            for tile_index in range(grid * grid)
            if tile_index % args.workers == worker_index
        }
        actual_indices = set()
        macs = 0
        for tile in result.get("tiles", []):
            op = tile.get("operation")
            if op not in OPERATIONS:
                raise ValueError(f"{path}: unknown operation {op}")
            tile_index = int(tile["tile_index"])
            key = (op, tile_index)
            if key in actual_indices or key not in expected_indices:
                raise ValueError(f"{path}: duplicate or misassigned output tile {key}")
            actual_indices.add(key)
            tile_row, tile_col = divmod(tile_index, grid)
            r0, r1, c0, c1 = bounds(n, tile_size, tile_row, tile_col)
            core = {
                "operation": op,
                "tile_index": tile_index,
                "tile_row": tile_row,
                "tile_col": tile_col,
                "bounds": [r0, r1, c0, c1],
                "shape": [r1 - r0, c1 - c0],
                "values": tile["values"],
            }
            if tile.get("bounds") != core["bounds"] or tile.get("shape") != core["shape"]:
                raise ValueError(f"{path}: tile {key} dimensions/bounds mismatch")
            if checksum(core) != tile.get("tile_sha256"):
                raise ValueError(f"{path}: tile {key} checksum mismatch")
            array = np.asarray(tile["values"], dtype=np.int64)
            if array.shape != tuple(core["shape"]):
                raise ValueError(f"{path}: tile {key} data shape mismatch")
            if coverage[op][tile_row, tile_col]:
                raise ValueError(f"tile {key} assigned more than once")
            results[op][r0:r1, c0:c1] = array
            coverage[op][tile_row, tile_col] += 1
            macs += (r1 - r0) * (c1 - c0) * n
        if actual_indices != expected_indices:
            raise ValueError(f"{path}: missing or unexpected operation/tile assignments")
        if len(actual_indices) != expected_per_worker:
            raise ValueError(f"{path}: output tile count mismatch")
        if int(result.get("multiply_accumulate_count", -1)) != macs:
            raise ValueError(f"{path}: operation count mismatch")
        stats = result.get("cache_stats", {})
        if int(stats.get("cache_hits", 0)) <= int(stats.get("cache_misses", 0)):
            raise ValueError(f"{path}: tile reuse did not exceed initial cache fill")
        if int(stats.get("cache_evictions", -1)) != 0:
            raise ValueError(f"{path}: cache evicted resident working-set tiles")
        worker_stats.append({
            "worker_index": worker_index,
            "worker_name": result.get("worker_name"),
            "output_tiles": len(actual_indices),
            "multiply_accumulate_count": macs,
            "compute_seconds": result["compute_seconds"],
            "cache_stats": stats,
            "cpu_count_logical": result.get("cpu_count_logical"),
            "peak_rss_platform_units": result.get("peak_rss_platform_units"),
            "worker_result_sha256": result_sha,
        })
    if seen_workers != set(range(args.workers)):
        raise ValueError("worker set is incomplete")
    for op in OPERATIONS:
        if not np.all(coverage[op] == 1):
            raise ValueError(f"{op}: output tile coverage has gaps or overlaps")
        if not np.array_equal(results[op], references[op]):
            mismatch = np.argwhere(results[op] != references[op])
            raise ValueError(f"{op}: mismatch at {mismatch[0].tolist()}")
    worker_stats.sort(key=lambda item: item["worker_index"])
    total_macs = len(OPERATIONS) * n * n * n
    report = {
        "status": "passed",
        "protocol": PROTOCOL,
        "matrix_shape": [n, n],
        "tile_shape": [tile_size, tile_size],
        "tile_grid": [grid, grid],
        "operations": list(OPERATIONS),
        "output_tiles_verified": len(OPERATIONS) * grid * grid,
        "output_tiles_verified_per_operation": grid * grid,
        "workers": args.workers,
        "operand_range": [0, 15],
        "accumulator": "int64 exact accumulation",
        "multiply_accumulate_count_all_operations": total_macs,
        "all_worker_caches_reused_tiles": True,
        "all_worker_caches_had_zero_evictions": True,
        "all_outputs_match_serial_references": True,
        "input_sha256": input_sha,
        "output_sha256": {op: checksum(results[op].astype(int).tolist()) for op in OPERATIONS},
        "serial_reference_seconds_all_operations": payload["serial_reference_seconds_all_operations"],
        "worker_stats": worker_stats,
        "memory_model_note": "Workers each receive a copy of the full input artifact, then reuse their own resident A/B tile cache. This is not shared physical RAM or live remote memory.",
        "timing_note": "No speedup claim: transfer, runner startup and independent host variability are not included in worker compute timers.",
    }
    Path(args.output).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--size", type=int, default=96)
    prep.add_argument("--tile-size", type=int, default=16)
    prep.add_argument("--seed", type=int, default=20261226)
    prep.add_argument("--output", default="dlme-input.json")
    prep.set_defaults(func=prepare)
    run = commands.add_parser("worker")
    run.add_argument("--input", required=True)
    run.add_argument("--worker-index", type=int, required=True)
    run.add_argument("--workers", type=int, default=2)
    run.add_argument("--worker-name", default=None)
    run.add_argument("--cache-tiles", type=int, default=128)
    run.add_argument("--output", required=True)
    run.set_defaults(func=worker)
    merge = commands.add_parser("aggregate")
    merge.add_argument("--input", required=True)
    merge.add_argument("--results-glob", required=True)
    merge.add_argument("--workers", type=int, default=2)
    merge.add_argument("--output", default="dlme-report.json")
    merge.set_defaults(func=aggregate)
    args = parser.parse_args()
    if args.command == "prepare" and (args.size < 2 or args.tile_size < 1):
        parser.error("size must be >=2 and tile size must be >=1")
    if args.command == "worker" and args.cache_tiles < 1:
        parser.error("cache-tiles must be >=1")
    if args.command == "worker" and not args.worker_name:
        args.worker_name = f"cpu-worker-{args.worker_index}"
    try:
        args.func(args)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise


if __name__ == "__main__":
    main()

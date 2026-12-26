#!/usr/bin/env python3
"""Transfer-aware MatrixFlow DLME: schedule only each worker's required matrix tiles."""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
import sys
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np

PROTOCOL = "MF-DLME-SHARD-v1"
OPERATIONS = ("base", "shift_a", "shift_b")


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")


def sha256(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def write_envelope(path, payload):
    digest = sha256(payload)
    Path(path).write_text(json.dumps({"payload": payload, "sha256": digest}, indent=2) + "\n")
    return digest


def read_envelope(path):
    envelope = json.loads(Path(path).read_text())
    if not isinstance(envelope, dict) or "payload" not in envelope or "sha256" not in envelope:
        raise ValueError(f"{path}: invalid envelope")
    actual = sha256(envelope["payload"])
    if actual != envelope["sha256"]:
        raise ValueError(f"{path}: envelope checksum mismatch")
    return envelope["payload"], actual


def tile_bounds(n, tile_size, row, col):
    r0, c0 = row * tile_size, col * tile_size
    return [r0, min(r0 + tile_size, n), c0, min(c0 + tile_size, n)]


def tile_core(name, row, col, bounds, values):
    r0, r1, c0, c1 = bounds
    return {
        "object_id": f"{name}:{row}:{col}",
        "matrix": name,
        "tile_row": row,
        "tile_col": col,
        "bounds": bounds,
        "shape": [r1 - r0, c1 - c0],
        "values": np.asarray(values, dtype=np.int64).astype(int).tolist(),
    }


def make_refs(a, b):
    identity = np.eye(a.shape[0], dtype=np.int64)
    return {
        "base": a @ b,
        "shift_a": (a + identity) @ b,
        "shift_b": a @ (b + identity),
    }


def split_rows(grid, worker, workers):
    start = worker * grid // workers
    stop = (worker + 1) * grid // workers
    if start == stop:
        raise ValueError("worker partition is empty; reduce worker count or increase matrix size")
    return start, stop


def prepare(args):
    if args.workers < 1 or args.workers > math.ceil(args.size / args.tile_size):
        raise ValueError("workers must be between 1 and the number of tile rows")
    rng = np.random.default_rng(args.seed)
    a = rng.integers(0, 16, (args.size, args.size), dtype=np.int16).astype(np.int64)
    b = rng.integers(0, 16, (args.size, args.size), dtype=np.int16).astype(np.int64)
    started = time.perf_counter()
    refs = make_refs(a, b)
    serial_seconds = time.perf_counter() - started
    n, tile = args.size, args.tile_size
    grid = math.ceil(n / tile)
    global_payload = {
        "protocol": PROTOCOL,
        "size": n,
        "tile_size": tile,
        "tile_grid": [grid, grid],
        "workers": args.workers,
        "seed": args.seed,
        "operations": list(OPERATIONS),
        "operand_encoding": "unsigned FP4-like source nodes 0..15",
        "accumulator": "int64 exact",
        "A": a.astype(int).tolist(),
        "B": b.astype(int).tolist(),
        "references": {key: value.astype(int).tolist() for key, value in refs.items()},
        "serial_reference_seconds_all_operations": round(serial_seconds, 8),
    }
    global_sha = write_envelope(args.global_output, global_payload)
    raw_full_bytes_per_worker = 2 * n * n * np.dtype(np.int64).itemsize
    worker_manifests = []
    total_assigned_bytes = 0
    for worker in range(args.workers):
        row_start, row_stop = split_rows(grid, worker, args.workers)
        required = {}
        # Each output row partition needs its A row tiles and all B column tiles.
        for row in range(row_start, row_stop):
            for k in range(grid):
                bounds = tile_bounds(n, tile, row, k)
                r0, r1, c0, c1 = bounds
                core = tile_core("A", row, k, bounds, a[r0:r1, c0:c1])
                required[core["object_id"]] = {**core, "sha256": sha256(core)}
        for k in range(grid):
            for col in range(grid):
                bounds = tile_bounds(n, tile, k, col)
                r0, r1, c0, c1 = bounds
                core = tile_core("B", k, col, bounds, b[r0:r1, c0:c1])
                required[core["object_id"]] = {**core, "sha256": sha256(core)}
        logical_bytes = sum(
            len(obj["values"]) * len(obj["values"][0]) * np.dtype(np.int64).itemsize
            for obj in required.values()
        )
        manifest = {
            "protocol": PROTOCOL,
            "worker_index": worker,
            "workers": args.workers,
            "worker_name": f"cpu-{chr(ord('a') + worker)}",
            "input_sha256": global_sha,
            "matrix_shape": [n, n],
            "tile_size": tile,
            "tile_grid": [grid, grid],
            "owned_output_tile_rows": [row_start, row_stop],
            "required_source_objects": sorted(required),
            "source_tile_count": len(required),
            "source_tile_logical_bytes": logical_bytes,
            "replicated_full_matrix_logical_bytes": raw_full_bytes_per_worker,
            "source_tiles": required,
        }
        path = args.worker_template.format(worker=worker)
        write_envelope(path, manifest)
        total_assigned_bytes += logical_bytes
        worker_manifests.append({
            "worker": worker,
            "rows": [row_start, row_stop],
            "source_tiles": len(required),
            "source_tile_logical_bytes": logical_bytes,
            "full_matrix_pair_logical_bytes": raw_full_bytes_per_worker,
            "logical_bytes_saved": raw_full_bytes_per_worker - logical_bytes,
        })
    print(json.dumps({
        "status": "prepared",
        "matrix_shape": [n, n],
        "tile_shape": [tile, tile],
        "tile_grid": [grid, grid],
        "workers": args.workers,
        "input_sha256": global_sha,
        "full_matrix_pair_logical_bytes_per_worker": raw_full_bytes_per_worker,
        "scheduled_source_logical_bytes_all_workers": total_assigned_bytes,
        "worker_manifests": worker_manifests,
    }, indent=2))


class TileCache:
    def __init__(self, source_tiles, capacity):
        if capacity < 1:
            raise ValueError("cache capacity must be >= 1")
        self.source = source_tiles
        self.capacity = capacity
        self.cache = OrderedDict()
        self.hits = 0
        self.misses = 0
        self.evictions = 0
        self.bytes_loaded = 0

    def get(self, object_id):
        if object_id in self.cache:
            self.hits += 1
            self.cache.move_to_end(object_id)
            return self.cache[object_id]
        self.misses += 1
        if object_id not in self.source:
            raise KeyError(f"worker was not assigned required source object {object_id}")
        obj = self.source[object_id]
        core = {key: obj[key] for key in (
            "object_id", "matrix", "tile_row", "tile_col", "bounds", "shape", "values"
        )}
        if sha256(core) != obj.get("sha256"):
            raise ValueError(f"source tile checksum mismatch: {object_id}")
        tile = np.asarray(obj["values"], dtype=np.int64)
        if tile.shape != tuple(obj["shape"]):
            raise ValueError(f"source tile shape mismatch: {object_id}")
        if len(self.cache) >= self.capacity:
            self.cache.popitem(last=False)
            self.evictions += 1
        self.cache[object_id] = tile
        self.bytes_loaded += int(tile.size * tile.dtype.itemsize)
        return tile

    def stats(self):
        accesses = self.hits + self.misses
        return {
            "capacity_tiles": self.capacity,
            "resident_tiles": len(self.cache),
            "hits": self.hits,
            "misses": self.misses,
            "evictions": self.evictions,
            "hit_rate": round(self.hits / accesses, 6) if accesses else 0.0,
            "logical_tile_bytes_loaded": self.bytes_loaded,
            "resident_bytes": sum(int(tile.nbytes) for tile in self.cache.values()),
        }


def load_global(path):
    payload, digest = read_envelope(path)
    if payload.get("protocol") != PROTOCOL:
        raise ValueError("global input protocol mismatch")
    n, tile = int(payload["size"]), int(payload["tile_size"])
    a = np.asarray(payload["A"], dtype=np.int64)
    b = np.asarray(payload["B"], dtype=np.int64)
    refs = {op: np.asarray(payload["references"][op], dtype=np.int64) for op in OPERATIONS}
    if a.shape != (n, n) or b.shape != (n, n) or any(x.shape != (n, n) for x in refs.values()):
        raise ValueError("global input shape mismatch")
    return payload, digest, a, b, refs


def worker(args):
    shard, shard_sha = read_envelope(args.shard)
    if shard.get("protocol") != PROTOCOL:
        raise ValueError("worker shard protocol mismatch")
    worker_index = int(shard["worker_index"])
    n, tile = map(int, (shard["matrix_shape"][0], shard["tile_size"]))
    grid = int(shard["tile_grid"][0])
    expected_rows = list(split_rows(grid, worker_index, int(shard["workers"])))
    if shard.get("owned_output_tile_rows") != expected_rows:
        raise ValueError("worker output ownership does not match deterministic schedule")
    source = shard["source_tiles"]
    if sorted(source) != shard["required_source_objects"]:
        raise ValueError("source manifest/object list mismatch")
    expected_keys = set()
    row_start, row_stop = expected_rows
    for row in range(row_start, row_stop):
        for k in range(grid):
            expected_keys.add(f"A:{row}:{k}")
    for k in range(grid):
        for col in range(grid):
            expected_keys.add(f"B:{k}:{col}")
    if set(source) != expected_keys:
        raise ValueError("worker received missing or unrequested source tiles")
    cache = TileCache(source, args.cache_tiles)
    started = time.perf_counter()
    output_tiles = []
    for operation in OPERATIONS:
        for row in range(row_start, row_stop):
            for col in range(grid):
                r0, r1, c0, c1 = tile_bounds(n, tile, row, col)
                result = np.zeros((r1 - r0, c1 - c0), dtype=np.int64)
                for k in range(grid):
                    left = cache.get(f"A:{row}:{k}")
                    right = cache.get(f"B:{k}:{col}")
                    if operation == "shift_a" and row == k:
                        left = left + np.eye(left.shape[0], dtype=np.int64)
                    elif operation == "shift_b" and k == col:
                        right = right + np.eye(right.shape[0], dtype=np.int64)
                    result += left @ right
                core = {
                    "operation": operation,
                    "tile_row": row,
                    "tile_col": col,
                    "bounds": [r0, r1, c0, c1],
                    "shape": list(result.shape),
                    "values": result.astype(int).tolist(),
                }
                output_tiles.append({**core, "sha256": sha256(core)})
    elapsed = time.perf_counter() - started
    stats = cache.stats()
    logical_input_bytes = sum(
        len(obj["values"]) * len(obj["values"][0]) * np.dtype(np.int64).itemsize
        for obj in source.values()
    )
    result_payload = {
        "protocol": PROTOCOL,
        "worker_index": worker_index,
        "worker_name": shard["worker_name"],
        "workers": int(shard["workers"]),
        "input_sha256": shard["input_sha256"],
        "shard_sha256": shard_sha,
        "matrix_shape": [n, n],
        "tile_size": tile,
        "owned_output_tile_rows": expected_rows,
        "required_source_tile_count": len(source),
        "source_tile_logical_bytes": logical_input_bytes,
        "full_matrix_pair_logical_bytes": int(shard["replicated_full_matrix_logical_bytes"]),
        "output_tiles": output_tiles,
        "output_tile_count": len(output_tiles),
        "operations": list(OPERATIONS),
        "compute_seconds": round(elapsed, 8),
        "cache_stats": stats,
    }
    output_sha = write_envelope(args.output, result_payload)
    print(json.dumps({
        "status": "worker-computed",
        "worker": shard["worker_name"],
        "output_tiles": len(output_tiles),
        "source_tiles_received": len(source),
        "source_tile_logical_bytes": logical_input_bytes,
        "full_matrix_pair_logical_bytes": shard["replicated_full_matrix_logical_bytes"],
        "logical_bytes_saved": int(shard["replicated_full_matrix_logical_bytes"]) - logical_input_bytes,
        "cache_stats": stats,
        "compute_seconds": round(elapsed, 8),
        "result_sha256": output_sha,
    }, indent=2))


def aggregate(args):
    global_payload, input_sha, a, b, refs = load_global(args.global_input)
    n, tile = a.shape[0], int(global_payload["tile_size"])
    grid = math.ceil(n / tile)
    paths = sorted(glob.glob(args.results_glob))
    if len(paths) != args.workers:
        raise ValueError(f"expected {args.workers} worker outputs, found {len(paths)}")
    results = {op: np.zeros((n, n), dtype=np.int64) for op in OPERATIONS}
    coverage = {op: np.zeros((grid, grid), dtype=np.int8) for op in OPERATIONS}
    seen_workers, worker_stats = set(), []
    full_pair_bytes = 2 * n * n * np.dtype(np.int64).itemsize
    for path in paths:
        output, output_sha = read_envelope(path)
        if output.get("protocol") != PROTOCOL or output.get("input_sha256") != input_sha:
            raise ValueError(f"{path}: protocol or input checksum mismatch")
        worker_index = int(output["worker_index"])
        if worker_index in seen_workers:
            raise ValueError(f"duplicate worker index {worker_index}")
        seen_workers.add(worker_index)
        expected_rows = list(split_rows(grid, worker_index, args.workers))
        if output.get("owned_output_tile_rows") != expected_rows:
            raise ValueError(f"{path}: unexpected worker row ownership")
        expected_tile_count = (expected_rows[1] - expected_rows[0]) * grid * len(OPERATIONS)
        if int(output.get("output_tile_count", -1)) != expected_tile_count:
            raise ValueError(f"{path}: output tile count mismatch")
        worker_macs = 0
        assigned = set()
        for item in output["output_tiles"]:
            op = item["operation"]
            if op not in OPERATIONS:
                raise ValueError(f"{path}: unknown operation")
            row, col = int(item["tile_row"]), int(item["tile_col"])
            if not expected_rows[0] <= row < expected_rows[1] or not 0 <= col < grid:
                raise ValueError(f"{path}: misassigned output tile")
            key = (op, row, col)
            if key in assigned or coverage[op][row, col]:
                raise ValueError(f"{path}: duplicate output tile {key}")
            assigned.add(key)
            expected_bounds = tile_bounds(n, tile, row, col)
            core = {
                "operation": op,
                "tile_row": row,
                "tile_col": col,
                "bounds": expected_bounds,
                "shape": [expected_bounds[1] - expected_bounds[0],
                          expected_bounds[3] - expected_bounds[2]],
                "values": item["values"],
            }
            if item.get("bounds") != core["bounds"] or item.get("shape") != core["shape"]:
                raise ValueError(f"{path}: output tile bounds/shape mismatch")
            if sha256(core) != item.get("sha256"):
                raise ValueError(f"{path}: output tile checksum mismatch")
            tile_values = np.asarray(item["values"], dtype=np.int64)
            if tile_values.shape != tuple(core["shape"]):
                raise ValueError(f"{path}: output tile data shape mismatch")
            r0, r1, c0, c1 = expected_bounds
            results[op][r0:r1, c0:c1] = tile_values
            coverage[op][row, col] += 1
            worker_macs += tile_values.shape[0] * tile_values.shape[1] * n
        expected_assigned = {
            (op, row, col)
            for op in OPERATIONS
            for row in range(expected_rows[0], expected_rows[1])
            for col in range(grid)
        }
        if assigned != expected_assigned:
            raise ValueError(f"{path}: worker output tile set incomplete")
        cache = output.get("cache_stats", {})
        if int(cache.get("evictions", -1)) != 0:
            raise ValueError(f"{path}: cache evictions detected")
        if int(cache.get("hits", 0)) <= int(cache.get("misses", 0)):
            raise ValueError(f"{path}: cache reuse insufficient")
        if int(cache.get("misses", -1)) != int(output["required_source_tile_count"]):
            raise ValueError(f"{path}: worker cache misses do not match received tile objects")
        if int(output["source_tile_logical_bytes"]) >= full_pair_bytes:
            raise ValueError(f"{path}: source tile bundle did not reduce logical input bytes")
        worker_stats.append({
            "worker_index": worker_index,
            "worker_name": output["worker_name"],
            "output_tiles": len(assigned),
            "source_tiles_received": int(output["required_source_tile_count"]),
            "source_tile_logical_bytes": int(output["source_tile_logical_bytes"]),
            "full_matrix_pair_logical_bytes": int(output["full_matrix_pair_logical_bytes"]),
            "logical_input_bytes_saved": full_pair_bytes - int(output["source_tile_logical_bytes"]),
            "cache_stats": cache,
            "compute_seconds": output["compute_seconds"],
            "worker_result_sha256": output_sha,
        })
    if seen_workers != set(range(args.workers)):
        raise ValueError("worker set incomplete")
    for op in OPERATIONS:
        if not np.all(coverage[op] == 1):
            raise ValueError(f"{op}: missing or overlapping output tiles")
        if not np.array_equal(results[op], refs[op]):
            mismatch = np.argwhere(results[op] != refs[op])
            raise ValueError(f"{op}: result mismatch at {mismatch[0].tolist()}")
    worker_stats.sort(key=lambda row: row["worker_index"])
    total_saved = sum(row["logical_input_bytes_saved"] for row in worker_stats)
    total_baseline = full_pair_bytes * args.workers
    total_scheduled = sum(row["source_tile_logical_bytes"] for row in worker_stats)
    report = {
        "status": "passed",
        "protocol": PROTOCOL,
        "matrix_shape": [n, n],
        "tile_shape": [tile, tile],
        "tile_grid": [grid, grid],
        "workers": args.workers,
        "operations": list(OPERATIONS),
        "output_tiles_verified": len(OPERATIONS) * grid * grid,
        "all_outputs_match_serial_references": True,
        "all_output_tiles_covered_exactly_once": True,
        "all_workers_received_only_assigned_source_tiles": True,
        "all_workers_reused_resident_tiles": True,
        "all_worker_caches_had_zero_evictions": True,
        "full_matrix_pair_baseline_logical_bytes_all_workers": total_baseline,
        "scheduled_source_tile_logical_bytes_all_workers": total_scheduled,
        "logical_input_bytes_saved_all_workers": total_saved,
        "logical_input_bytes_reduction_percent": round(100 * total_saved / total_baseline, 4),
        "input_sha256": input_sha,
        "output_sha256": {op: sha256(results[op].astype(int).tolist()) for op in OPERATIONS},
        "serial_reference_seconds_all_operations": global_payload["serial_reference_seconds_all_operations"],
        "worker_stats": worker_stats,
        "important_limitations": [
            "Workers receive distinct precomputed tile bundles via GitHub artifacts, not live peer-to-peer memory transfers.",
            "Every worker still stores its own assigned tiles in local RAM; no shared physical RAM is created.",
            "Logical matrix-value bytes exclude JSON and artifact packaging overhead.",
            "FP4-like source values are widened to int64 for exact accumulation; this is not native FP4 multiplication.",
            "No performance speedup is claimed."
        ]
    }
    Path(args.output).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--size", type=int, default=96)
    p.add_argument("--tile-size", type=int, default=16)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=20261226)
    p.add_argument("--global-output", default="global-input.json")
    p.add_argument("--worker-template", default="worker-{worker}-shard.json")
    p.set_defaults(func=prepare)
    p = sub.add_parser("worker")
    p.add_argument("--shard", required=True)
    p.add_argument("--cache-tiles", type=int, default=64)
    p.add_argument("--output", required=True)
    p.set_defaults(func=worker)
    p = sub.add_parser("aggregate")
    p.add_argument("--global-input", required=True)
    p.add_argument("--results-glob", required=True)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--output", default="dlme-sharded-report.json")
    p.set_defaults(func=aggregate)
    args = parser.parse_args()
    if args.command == "prepare" and (args.size < 2 or args.tile_size < 1 or args.workers < 1):
        parser.error("size, tile-size, and workers must be positive; size must be >= 2")
    try:
        args.func(args)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise


if __name__ == "__main__":
    main()

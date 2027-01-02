#!/usr/bin/env python3
"""Artifact-mediated multi-runner driver for the MatrixFlow 3D CA demo.

Each worker job receives the packed global state, computes one FP4 partition
through the bounded HyperCloud worker task, and uploads a packed partition.
The coordinator merges partitions between generations.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

from ca3d import (
    Block, assemble_blocks, build_worker_payload, digest, initialize,
    pack_fp4, parse_grid, split_blocks, step_reference, unpack_fp4,
    worker_result_to_block,
)

HYPERCLOUD_DIR = Path(__file__).resolve().parents[1] / "hypercloud"
sys.path.insert(0, str(HYPERCLOUD_DIR))
import runner_task  # noqa: E402


def parse_coord(value: str) -> tuple[int, int, int]:
    try:
        parts = tuple(int(x) for x in value.lower().replace(",", "-").split("-"))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected X-Y-Z") from exc
    if len(parts) != 3 or min(parts) < 0:
        raise argparse.ArgumentTypeError("expected three non-negative coordinates")
    return parts


def _read_global(path: str, size: int) -> bytearray:
    packed = bytearray(Path(path).read_bytes())
    return unpack_fp4(packed, size ** 3)


def _write_json(path: str, value: dict) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(value, sort_keys=True, indent=2) + "\n",
                      encoding="utf-8")


def initialize_artifact(size: int, seed: int, density: int, output: str) -> dict:
    dims = (size, size, size)
    cells = initialize(*dims, seed=seed, density_pct=density)
    packed = pack_fp4(cells)
    target = Path(output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(packed)
    return {
        "dimensions": list(dims),
        "seed": seed,
        "density_pct": density,
        "cells": len(cells),
        "packed_bytes": len(packed),
        "state_sha256": digest(cells),
        "packed_sha256": hashlib.sha256(packed).hexdigest(),
    }


def compute_partition(input_state: str, size: int, grid: tuple[int, int, int],
                      coord: tuple[int, int, int], output: str,
                      metadata_path: str) -> dict:
    dims = (size, size, size)
    initial = _read_global(input_state, size)
    blocks = split_blocks(initial, dims, grid)
    started = time.perf_counter()
    payload = build_worker_payload(blocks, dims, grid, coord)
    result = runner_task.execute("matrixflow.ca3d.partition_step", payload)
    shape = (size // grid[0], size // grid[1], size // grid[2])
    updated = worker_result_to_block(coord, result, shape)
    packed = pack_fp4(updated.core)
    target = Path(output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(packed)
    metadata = {
        "coord": list(coord),
        "core_shape": list(shape),
        "core_cells": len(updated.core),
        "core_sha256": hashlib.sha256(packed).hexdigest(),
        "elapsed_seconds": time.perf_counter() - started,
        "execution_device": result["execution_device"],
        "worker_task": "matrixflow.ca3d.partition_step",
    }
    _write_json(metadata_path, metadata)
    return metadata


def merge_partitions(parts_dir: str, size: int, grid: tuple[int, int, int],
                     output: str, metadata_path: str) -> dict:
    dims = (size, size, size)
    px, py, pz = grid
    shape = (size // px, size // py, size // pz)
    core_count = shape[0] * shape[1] * shape[2]
    folder = Path(parts_dir)
    blocks = {}
    worker_metadata = []
    for bz in range(pz):
        for by in range(py):
            for bx in range(px):
                coord = (bx, by, bz)
                key = f"{bx}-{by}-{bz}"
                packed = bytearray((folder / f"part-{key}.bin").read_bytes())
                meta = json.loads((folder / f"meta-{key}.json").read_text(encoding="utf-8"))
                actual = hashlib.sha256(packed).hexdigest()
                if meta.get("coord") != list(coord) or meta.get("core_sha256") != actual:
                    raise ValueError(f"partition_integrity_failure:{key}")
                core = unpack_fp4(packed, core_count)
                blocks[coord] = Block(coord, core)
                worker_metadata.append(meta)
    cells = assemble_blocks(blocks, dims, grid)
    packed_global = pack_fp4(cells)
    target = Path(output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(packed_global)
    metadata = {
        "dimensions": list(dims),
        "grid": list(grid),
        "workers": len(blocks),
        "cells": len(cells),
        "packed_bytes": len(packed_global),
        "state_sha256": digest(cells),
        "packed_sha256": hashlib.sha256(packed_global).hexdigest(),
        "worker_elapsed_seconds": [m["elapsed_seconds"] for m in worker_metadata],
    }
    _write_json(metadata_path, metadata)
    return metadata


def verify_artifact(input_state: str, size: int, steps: int,
                    seed: int, density: int) -> dict:
    dims = (size, size, size)
    observed = _read_global(input_state, size)
    reference = initialize(*dims, seed=seed, density_pct=density)
    for _ in range(steps):
        reference = step_reference(reference, *dims)
    exact = observed == reference
    result = {
        "dimensions": list(dims),
        "steps": steps,
        "cells": len(observed),
        "cell_updates": len(observed) * steps,
        "exact_match": exact,
        "state_sha256": digest(observed),
        "reference_sha256": digest(reference),
        "packed_sha256": hashlib.sha256(pack_fp4(observed)).hexdigest(),
        "execution_device": "CPU",
    }
    if not exact:
        raise SystemExit("distributed_generation_verification_failed")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    init_p = sub.add_parser("init")
    init_p.add_argument("--size", type=int, default=32)
    init_p.add_argument("--seed", type=int, default=1)
    init_p.add_argument("--density", type=int, default=18)
    init_p.add_argument("--output", required=True)

    worker_p = sub.add_parser("worker")
    worker_p.add_argument("--size", type=int, default=32)
    worker_p.add_argument("--grid", type=parse_grid, default=(2, 2, 2))
    worker_p.add_argument("--coord", type=parse_coord, required=True)
    worker_p.add_argument("--input", required=True)
    worker_p.add_argument("--output", required=True)
    worker_p.add_argument("--metadata", required=True)

    merge_p = sub.add_parser("merge")
    merge_p.add_argument("--size", type=int, default=32)
    merge_p.add_argument("--grid", type=parse_grid, default=(2, 2, 2))
    merge_p.add_argument("--parts-dir", required=True)
    merge_p.add_argument("--output", required=True)
    merge_p.add_argument("--metadata", required=True)

    verify_p = sub.add_parser("verify")
    verify_p.add_argument("--size", type=int, default=32)
    verify_p.add_argument("--steps", type=int, required=True)
    verify_p.add_argument("--seed", type=int, default=1)
    verify_p.add_argument("--density", type=int, default=18)
    verify_p.add_argument("--input", required=True)

    args = parser.parse_args()
    if args.command == "init":
        result = initialize_artifact(args.size, args.seed, args.density, args.output)
    elif args.command == "worker":
        result = compute_partition(args.input, args.size, args.grid, args.coord,
                                   args.output, args.metadata)
    elif args.command == "merge":
        result = merge_partitions(args.parts_dir, args.size, args.grid,
                                  args.output, args.metadata)
    else:
        result = verify_artifact(args.input, args.size, args.steps, args.seed, args.density)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()

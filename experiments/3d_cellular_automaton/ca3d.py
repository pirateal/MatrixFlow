#!/usr/bin/env python3
"""Deterministic CPU-only 3D, 16-state cellular automaton.

Each cell stores one FP4 value (0..15). State 1 is the active wavefront;
states 2..15 are refractory/age states. A quiescent cell becomes active when
exactly two or three of its six von-Neumann neighbours are active.
The lattice uses periodic boundaries.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
from pathlib import Path
import time
from dataclasses import dataclass


def flat_index(x: int, y: int, z: int, nx: int, ny: int) -> int:
    return (z * ny + y) * nx + x


def initialize(nx: int, ny: int, nz: int, seed: int = 1,
               density_pct: int = 18) -> bytearray:
    if min(nx, ny, nz) <= 0:
        raise ValueError("dimensions_must_be_positive")
    if not 0 <= density_pct <= 100:
        raise ValueError("density_pct_out_of_range")
    state = seed & 0xFFFFFFFF
    cells = bytearray(nx * ny * nz)
    threshold = density_pct * 256 // 100
    for i in range(len(cells)):
        state = (1664525 * state + 1013904223) & 0xFFFFFFFF
        cells[i] = 1 if (state >> 24) < threshold else 0
    return cells


def transition(current: int, active_neighbours: int) -> int:
    if current == 0:
        return 1 if active_neighbours in (2, 3) else 0
    return (current + 1) & 0x0F


def step_reference(cells: bytearray, nx: int, ny: int, nz: int) -> bytearray:
    if len(cells) != nx * ny * nz:
        raise ValueError("lattice_size_mismatch")
    out = bytearray(len(cells))
    plane = nx * ny
    for z in range(nz):
        zm, zp = (z - 1) % nz, (z + 1) % nz
        for y in range(ny):
            ym, yp = (y - 1) % ny, (y + 1) % ny
            row = z * plane + y * nx
            for x in range(nx):
                xm, xp = (x - 1) % nx, (x + 1) % nx
                i = row + x
                active = (
                    (cells[row + xm] == 1)
                    + (cells[row + xp] == 1)
                    + (cells[z * plane + ym * nx + x] == 1)
                    + (cells[z * plane + yp * nx + x] == 1)
                    + (cells[zm * plane + y * nx + x] == 1)
                    + (cells[zp * plane + y * nx + x] == 1)
                )
                out[i] = transition(cells[i], int(active))
    return out


@dataclass
class Block:
    coord: tuple[int, int, int]
    core: bytearray


def split_blocks(cells: bytearray, dims: tuple[int, int, int],
                 grid: tuple[int, int, int]) -> dict[tuple[int, int, int], Block]:
    nx, ny, nz = dims
    px, py, pz = grid
    if min(px, py, pz) <= 0:
        raise ValueError("partition_counts_must_be_positive")
    if nx % px or ny % py or nz % pz:
        raise ValueError("dimensions_must_be_divisible_by_partition_grid")
    if len(cells) != nx * ny * nz:
        raise ValueError("lattice_size_mismatch")
    lx, ly, lz = nx // px, ny // py, nz // pz
    blocks = {}
    for bz in range(pz):
        for by in range(py):
            for bx in range(px):
                core = bytearray(lx * ly * lz)
                for z in range(lz):
                    for y in range(ly):
                        src = flat_index(bx * lx, by * ly + y, bz * lz + z, nx, ny)
                        dst = flat_index(0, y, z, lx, ly)
                        core[dst:dst + lx] = cells[src:src + lx]
                blocks[(bx, by, bz)] = Block((bx, by, bz), core)
    return blocks


def assemble_blocks(blocks: dict[tuple[int, int, int], Block],
                    dims: tuple[int, int, int],
                    grid: tuple[int, int, int]) -> bytearray:
    nx, ny, nz = dims
    px, py, pz = grid
    lx, ly, lz = nx // px, ny // py, nz // pz
    cells = bytearray(nx * ny * nz)
    for (bx, by, bz), block in blocks.items():
        for z in range(lz):
            for y in range(ly):
                src = flat_index(0, y, z, lx, ly)
                dst = flat_index(bx * lx, by * ly + y, bz * lz + z, nx, ny)
                cells[dst:dst + lx] = block.core[src:src + lx]
    return cells


def step_partitioned(blocks: dict[tuple[int, int, int], Block],
                     dims: tuple[int, int, int],
                     grid: tuple[int, int, int]) -> dict[tuple[int, int, int], Block]:
    """One synchronous step with explicit one-cell halo exchange."""
    nx, ny, nz = dims
    px, py, pz = grid
    lx, ly, lz = nx // px, ny // py, nz // pz
    hx, hy, hz = lx + 2, ly + 2, lz + 2
    next_blocks = {}

    # Fill each block's one-cell halo from the owning neighbouring block.
    # Periodic global boundaries wrap to the opposite side of the lattice.
    for coord, block in blocks.items():
        bx, by, bz = coord
        halo = bytearray(hx * hy * hz)
        for z in range(hz):
            gz = (bz * lz + z - 1) % nz
            sbz, lz_src = divmod(gz, lz)
            for y in range(hy):
                gy = (by * ly + y - 1) % ny
                sby, ly_src = divmod(gy, ly)
                for x in range(hx):
                    gx = (bx * lx + x - 1) % nx
                    sbx, lx_src = divmod(gx, lx)
                    source = blocks[(sbx, sby, sbz)].core
                    halo[flat_index(x, y, z, hx, hy)] = source[
                        flat_index(lx_src, ly_src, lz_src, lx, ly)
                    ]

        out = bytearray(lx * ly * lz)
        for z in range(1, lz + 1):
            for y in range(1, ly + 1):
                for x in range(1, lx + 1):
                    i = flat_index(x, y, z, hx, hy)
                    active = (
                        (halo[i - 1] == 1) + (halo[i + 1] == 1)
                        + (halo[i - hx] == 1) + (halo[i + hx] == 1)
                        + (halo[i - hx * hy] == 1) + (halo[i + hx * hy] == 1)
                    )
                    out[flat_index(x - 1, y - 1, z - 1, lx, ly)] = transition(
                        halo[i], int(active)
                    )
        next_blocks[coord] = Block(coord, out)
    return next_blocks


def run_partitioned(initial: bytearray, dims: tuple[int, int, int],
                    grid: tuple[int, int, int], steps: int) -> bytearray:
    if steps < 0:
        raise ValueError("steps_must_be_non_negative")
    blocks = split_blocks(initial, dims, grid)
    for _ in range(steps):
        blocks = step_partitioned(blocks, dims, grid)
    return assemble_blocks(blocks, dims, grid)


def pack_fp4(cells: bytearray) -> bytearray:
    """Pack two logical FP4 cell states per byte, low nibble first."""
    packed = bytearray((len(cells) + 1) // 2)
    for i, value in enumerate(cells):
        if value > 0x0F:
            raise ValueError("cell_state_outside_fp4_range")
        if i & 1:
            packed[i >> 1] |= value << 4
        else:
            packed[i >> 1] = value
    return packed


def unpack_fp4(packed: bytearray, cell_count: int) -> bytearray:
    """Unpack low-nibble-first FP4 states into the byte-backed working array."""
    if cell_count < 0 or len(packed) != (cell_count + 1) // 2:
        raise ValueError("packed_fp4_length_mismatch")
    if cell_count & 1 and packed and (packed[-1] & 0xF0):
        raise ValueError("nonzero_fp4_padding_nibble")
    cells = bytearray(cell_count)
    for i in range(cell_count):
        value = packed[i >> 1]
        cells[i] = (value >> 4) & 0x0F if i & 1 else value & 0x0F
    return cells



def build_worker_payload(blocks: dict[tuple[int, int, int], Block],
                         dims: tuple[int, int, int],
                         grid: tuple[int, int, int],
                         coord: tuple[int, int, int]) -> dict:
    """Build a compact FP4 halo message for one HyperCloud worker task."""
    nx, ny, nz = dims
    px, py, pz = grid
    lx, ly, lz = nx // px, ny // py, nz // pz
    if coord not in blocks:
        raise ValueError("unknown_partition_coordinate")
    bx, by, bz = coord
    hx, hy, hz = lx + 2, ly + 2, lz + 2
    halo = bytearray(hx * hy * hz)
    for z in range(hz):
        gz = (bz * lz + z - 1) % nz
        sbz, lz_src = divmod(gz, lz)
        for y in range(hy):
            gy = (by * ly + y - 1) % ny
            sby, ly_src = divmod(gy, ly)
            for x in range(hx):
                gx = (bx * lx + x - 1) % nx
                sbx, lx_src = divmod(gx, lx)
                source = blocks[(sbx, sby, sbz)].core
                halo[flat_index(x, y, z, hx, hy)] = source[
                    flat_index(lx_src, ly_src, lz_src, lx, ly)
                ]
    packed = pack_fp4(halo)
    return {
        "core_shape": [lx, ly, lz],
        "halo_fp4_base64": base64.b64encode(packed).decode("ascii"),
    }


def worker_result_to_block(coord: tuple[int, int, int], result: dict,
                           core_shape: tuple[int, int, int]) -> Block:
    """Validate and decode a worker's packed FP4 partition result."""
    packed = base64.b64decode(result["core_fp4_base64"], validate=True)
    count = core_shape[0] * core_shape[1] * core_shape[2]
    if digest(packed) != result.get("core_sha256"):
        raise ValueError("worker_result_digest_mismatch")
    return Block(coord, unpack_fp4(packed, count))



def write_vti(path: str, cells: bytearray,
              dims: tuple[int, int, int]) -> None:
    """Write a dependency-free VTK ImageData volume for voxel inspection."""
    nx, ny, nz = dims
    if len(cells) != nx * ny * nz:
        raise ValueError("lattice_size_mismatch")
    if any(value > 15 for value in cells):
        raise ValueError("cell_state_outside_fp4_range")
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    values = []
    for start in range(0, len(cells), 32):
        values.append(" ".join(str(value) for value in cells[start:start + 32]))
    extent = f"0 {nx} 0 {ny} 0 {nz}"
    xml = (
        '<?xml version="1.0"?>\n'
        '<VTKFile type="ImageData" version="1.0" byte_order="LittleEndian">\n'
        f'  <ImageData WholeExtent="{extent}" Origin="0 0 0" Spacing="1 1 1">\n'
        f'    <Piece Extent="{extent}">\n'
        '      <CellData Scalars="state">\n'
        '        <DataArray type="UInt8" Name="state" NumberOfComponents="1" format="ascii">\n'
        + "\n".join(values) + "\n"
        + '        </DataArray>\n'
        '      </CellData>\n'
        '      <PointData/>\n'
        '    </Piece>\n'
        '  </ImageData>\n'
        '</VTKFile>\n'
    )
    target.write_text(xml, encoding="utf-8")


def digest(cells: bytearray) -> str:
    return hashlib.sha256(cells).hexdigest()


def parse_grid(value: str) -> tuple[int, int, int]:
    try:
        parts = tuple(int(x) for x in value.lower().replace(",", "x").split("x"))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected PxQxR") from exc
    if len(parts) != 3 or min(parts) <= 0:
        raise argparse.ArgumentTypeError("expected three positive partition counts")
    return parts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=32, help="cubic lattice edge")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--density", type=int, default=18)
    parser.add_argument("--partitions", type=parse_grid, default=(2, 2, 2))
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--export-vti", help="write a ParaView-compatible 3D voxel volume")
    args = parser.parse_args()
    if args.size <= 0 or args.steps < 0:
        parser.error("size must be positive and steps non-negative")
    dims = (args.size, args.size, args.size)
    initial = initialize(*dims, seed=args.seed, density_pct=args.density)

    start = time.perf_counter()
    distributed = run_partitioned(initial, dims, args.partitions, args.steps)
    elapsed = time.perf_counter() - start
    packed_state = pack_fp4(distributed)
    state_histogram = {str(value): distributed.count(value) for value in range(16)}
    result = {
        "dimensions": list(dims),
        "cells": len(initial),
        "states": 16,
        "rule": "excitable_6_neighbour_2_or_3",
        "boundary": "periodic",
        "steps": args.steps,
        "partition_grid": list(args.partitions),
        "logical_partitions": args.partitions[0] * args.partitions[1] * args.partitions[2],
        "elapsed_seconds": elapsed,
        "cell_updates": len(initial) * args.steps,
        "cell_updates_per_second": (len(initial) * args.steps) / max(elapsed, 1e-12),
        "active_cells": state_histogram["1"],
        "non_quiescent_cells": len(distributed) - state_histogram["0"],
        "state_histogram": state_histogram,
        "state_sha256": digest(distributed),
        "packed_state_bytes": len(packed_state),
        "packed_state_sha256": digest(packed_state),
        "execution_device": "CPU",
    }
    if args.export_vti:
        write_vti(args.export_vti, distributed, dims)
        result["vti_exported"] = True
    if args.verify:
        reference = initial
        for _ in range(args.steps):
            reference = step_reference(reference, *dims)
        result["reference_sha256"] = digest(reference)
        result["exact_match"] = reference == distributed
        if not result["exact_match"]:
            raise SystemExit("verification_failed: partitioned state differs from reference")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()

"""Bit-plane operations over shared packed FP4 storage.

Each byte holds two FP4 cells. A selected bit plane is extracted into one
bit per cell (eight cells per output byte), operated on, and returned as a
compact derived result. The source cubes are never expanded into per-cell
objects.
"""
from __future__ import annotations

from overlapping_cube import CELL_COUNT, PackedFP4Cube


def pack_plane_pairs(cube: PackedFP4Cube, plane: int) -> bytearray:
    """Pack the selected bit from FP4 cells into one bit per cell.

    Output is a temporary 32 KiB view: eight cells per output byte.
    """
    if not 0 <= plane < 4:
        raise ValueError("FP4 plane must be 0..3")
    out = bytearray(CELL_COUNT // 8)
    for byte_index, packed in enumerate(cube.data):
        low = (packed >> plane) & 1
        high = (packed >> (4 + plane)) & 1
        pair = low | (high << 1)
        out_index = byte_index >> 2
        shift = (byte_index & 3) * 2
        out[out_index] |= pair << shift
    return out


def combine_plane(a: PackedFP4Cube, b: PackedFP4Cube, plane: int,
                  operation: str) -> bytearray:
    """Combine corresponding plane bits; result is one bit per FP4 cell."""
    if operation not in ("and", "xor", "or"):
        raise ValueError("operation must be and, xor, or")
    pa = pack_plane_pairs(a, plane)
    pb = pack_plane_pairs(b, plane)
    if operation == "and":
        return bytearray(x & y for x, y in zip(pa, pb))
    if operation == "xor":
        return bytearray(x ^ y for x, y in zip(pa, pb))
    return bytearray(x | y for x, y in zip(pa, pb))


def plane_result_bit(result: bytearray, index: int) -> int:
    if not 0 <= index < CELL_COUNT:
        raise IndexError(index)
    return (result[index >> 3] >> (index & 7)) & 1


def projection_collision_count():
    """Drop Z from a 64^3 cube: count how many cells share each (X,Y)."""
    return 64 * 64, 64, CELL_COUNT

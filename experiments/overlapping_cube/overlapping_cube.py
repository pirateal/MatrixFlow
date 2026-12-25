"""Packed FP4 cube and exact non-duplicating coordinate views."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations, product
from typing import Iterable

SIDE = 64
CELL_COUNT = SIDE ** 3
BITS_PER_CELL = 4
STORAGE_BYTES = CELL_COUNT // 2


def linear_index(x: int, y: int, z: int) -> int:
    for value in (x, y, z):
        if not 0 <= value < SIDE:
            raise ValueError("cube coordinate outside 0..63")
    return (x * SIDE + y) * SIDE + z


def cube_orientations():
    """Yield all 48 signed axis permutations as (permutation, flips)."""
    for perm in permutations((0, 1, 2)):
        for flips in product((0, 1), repeat=3):
            yield perm, flips


def orient_coordinate(coord: tuple[int, int, int], perm, flips):
    return tuple((SIDE - 1 - coord[perm[i]]) if flips[i] else coord[perm[i]]
                 for i in range(3))


def inverse_orientation(perm, flips):
    inverse_perm = [0, 0, 0]
    inverse_flips = [0, 0, 0]
    for output_axis, input_axis in enumerate(perm):
        inverse_perm[input_axis] = output_axis
        inverse_flips[input_axis] = flips[output_axis]
    return tuple(inverse_perm), tuple(inverse_flips)


def split_hierarchical(coord: tuple[int, int, int]):
    """Split each 6-bit coordinate into 3-bit macro and 3-bit local parts."""
    macro = tuple(v >> 3 for v in coord)
    local = tuple(v & 7 for v in coord)
    return macro, local


def join_hierarchical(macro, local):
    if any(not 0 <= v < 8 for v in (*macro, *local)):
        raise ValueError("macro and local coordinates must be 3-bit values")
    return tuple((macro[i] << 3) | local[i] for i in range(3))


@dataclass
class PackedFP4Cube:
    """Two FP4 cells per byte; the backing array is the only payload storage."""
    data: bytearray

    @classmethod
    def zeroed(cls):
        return cls(bytearray(STORAGE_BYTES))

    def __post_init__(self):
        if len(self.data) != STORAGE_BYTES:
            raise ValueError(f"expected exactly {STORAGE_BYTES} bytes")
        if not isinstance(self.data, bytearray):
            raise TypeError("data must be a mutable bytearray")

    def get_index(self, index: int) -> int:
        if not 0 <= index < CELL_COUNT:
            raise IndexError(index)
        packed = self.data[index >> 1]
        return (packed >> (4 if index & 1 else 0)) & 0xF

    def set_index(self, index: int, value: int):
        if not 0 <= index < CELL_COUNT:
            raise IndexError(index)
        if not 0 <= value <= 0xF:
            raise ValueError("FP4 value must be 0..15")
        byte_index = index >> 1
        shift = 4 if index & 1 else 0
        mask = 0xF << shift
        self.data[byte_index] = (self.data[byte_index] & ~mask) | (value << shift)

    def get(self, x: int, y: int, z: int) -> int:
        return self.get_index(linear_index(x, y, z))

    def set(self, x: int, y: int, z: int, value: int):
        self.set_index(linear_index(x, y, z), value)

    def get_oriented(self, coord, perm, flips) -> int:
        """Read the same physical cube through a transformed coordinate frame."""
        return self.get(*orient_coordinate(coord, perm, flips))

    def get_plane(self, plane: int, x: int, y: int, z: int) -> int:
        if not 0 <= plane < 4:
            raise ValueError("FP4 plane must be 0..3")
        return (self.get(x, y, z) >> plane) & 1

    def reconstruct_from_planes(self, x: int, y: int, z: int) -> int:
        return sum(self.get_plane(p, x, y, z) << p for p in range(4))

    def read_hierarchical(self, macro, local) -> int:
        return self.get(*join_hierarchical(macro, local))

    @property
    def storage_bits(self):
        return len(self.data) * 8

    @property
    def possible_states_exponent(self):
        return self.storage_bits

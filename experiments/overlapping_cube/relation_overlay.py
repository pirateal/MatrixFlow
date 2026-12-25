"""Sparse multi-relation overlay on one packed FP4 cube.

The cube payload is not copied. Relationship edges are additional information
and are explicitly charged at 40 logical bits per edge:
source(18) + relation(4) + destination(18).
"""
from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass
from typing import Iterable

SIDE = 64
CELL_COUNT = SIDE ** 3
COORD_BITS = 18
RELATION_BITS = 4
EDGE_BITS = COORD_BITS + RELATION_BITS + COORD_BITS
DEST_MASK = (1 << COORD_BITS) - 1
RELATION_COUNT = 1 << RELATION_BITS


def encode_coord(x: int, y: int, z: int) -> int:
    if any(not 0 <= v < SIDE for v in (x, y, z)):
        raise ValueError("coordinates must be in 0..63")
    return (x << 12) | (y << 6) | z


def decode_coord(address: int) -> tuple[int, int, int]:
    if not 0 <= address < CELL_COUNT:
        raise ValueError("address outside 18-bit cube")
    return (address >> 12, (address >> 6) & 63, address & 63)


@dataclass(frozen=True, order=True)
class Relation:
    source: int
    relation: int
    destination: int

    def __post_init__(self):
        if not 0 <= self.source < CELL_COUNT:
            raise ValueError("source outside cube")
        if not 0 <= self.destination < CELL_COUNT:
            raise ValueError("destination outside cube")
        if not 0 <= self.relation < RELATION_COUNT:
            raise ValueError("relation must be 0..15")

    def packed(self) -> int:
        return ((self.source << RELATION_BITS | self.relation) << COORD_BITS) | self.destination


class SparseRelationOverlay:
    """Sorted packed edge records; no per-edge Python object in the logical format."""

    def __init__(self, relations: Iterable[Relation] = ()):
        self._records = sorted(r.packed() for r in relations)

    @property
    def edge_count(self) -> int:
        return len(self._records)

    @property
    def logical_storage_bits(self) -> int:
        return self.edge_count * EDGE_BITS

    def add(self, source: int, relation: int, destination: int) -> None:
        item = Relation(source, relation, destination).packed()
        # Keep the sorted representation deterministic and duplicate-free.
        i = bisect_left(self._records, item)
        if i == len(self._records) or self._records[i] != item:
            self._records.insert(i, item)

    def query_sorted(self, source: int, relation: int) -> list[int]:
        if not 0 <= source < CELL_COUNT or not 0 <= relation < RELATION_COUNT:
            raise ValueError("invalid source or relation")
        prefix = (source << RELATION_BITS) | relation
        lo = prefix << COORD_BITS
        hi = (prefix + 1) << COORD_BITS
        left = bisect_left(self._records, lo)
        right = bisect_left(self._records, hi, left)
        return [record & DEST_MASK for record in self._records[left:right]]

    def query_scan(self, source: int, relation: int) -> list[int]:
        """Reference implementation: inspect every edge."""
        out = []
        prefix = (source << RELATION_BITS) | relation
        for record in self._records:
            if (record >> COORD_BITS) == prefix:
                out.append(record & DEST_MASK)
        return out

    def packed_records(self) -> tuple[int, ...]:
        return tuple(self._records)


def dense_adjacency_bits(relation_count: int = RELATION_COUNT) -> int:
    """One directed bit per possible source/destination pair and relation."""
    if not 0 <= relation_count <= RELATION_COUNT:
        raise ValueError("relation_count must be 0..16")
    return relation_count * CELL_COUNT * CELL_COUNT

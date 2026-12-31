"""Discrete Matrix Cylinder topology kernel, v0.1.

Rows are bounded (open ends); columns are periodic (circumference).
Each cell stores one 4-bit symbol. The stencil is defined over Z/16Z.
This is an explicit first software model of a cylinder, not a claim about
the final physical or mathematical CCA/Matrix Cylinder specification.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class CylinderMatrix:
    rows: int
    cols: int
    data: tuple[int, ...]

    def __post_init__(self) -> None:
        if self.rows < 1 or self.cols < 3:
            raise ValueError("cylinder requires rows >= 1 and circumference >= 3")
        if len(self.data) != self.rows * self.cols:
            raise ValueError("data length does not match cylinder dimensions")
        if any(not 0 <= int(v) <= 15 for v in self.data):
            raise ValueError("cylinder state values must be 4-bit symbols [0, 15]")
        object.__setattr__(self, "data", tuple(int(v) for v in self.data))

    @classmethod
    def from_rows(cls, rows: Iterable[Iterable[int]]) -> "CylinderMatrix":
        materialized = [tuple(int(v) for v in row) for row in rows]
        if not materialized or not materialized[0]:
            raise ValueError("cylinder must not be empty")
        width = len(materialized[0])
        if any(len(row) != width for row in materialized):
            raise ValueError("cylinder rows must have equal length")
        return cls(len(materialized), width,
                   tuple(v for row in materialized for v in row))

    def index(self, row: int, col: int) -> int:
        if not 0 <= row < self.rows:
            raise IndexError("row is outside the open cylinder boundary")
        if not 0 <= col < self.cols:
            raise IndexError("column coordinate out of range")
        return row * self.cols + col

    def at(self, row: int, col: int) -> int:
        return self.data[self.index(row, col)]

    def neighbors(self, row: int, col: int) -> dict[str, tuple[int, int] | None]:
        self.index(row, col)
        return {
            "north": (row - 1, col) if row > 0 else None,
            "east": (row, (col + 1) % self.cols),
            "south": (row + 1, col) if row + 1 < self.rows else None,
            "west": (row, (col - 1) % self.cols),
        }

    def step(self, center: int = 1, north: int = 1, east: int = 1,
             south: int = 1, west: int = 1, bias: int = 0) -> "CylinderMatrix":
        """Apply a weighted local stencil; missing open-boundary neighbours contribute 0."""
        coeffs = (center, north, east, south, west, bias)
        if any(not isinstance(v, int) for v in coeffs):
            raise TypeError("stencil coefficients must be integers")
        out = []
        for r in range(self.rows):
            for c in range(self.cols):
                n = self.neighbors(r, c)
                total = center * self.at(r, c) + bias
                for direction, weight in (("north", north), ("east", east),
                                          ("south", south), ("west", west)):
                    coord = n[direction]
                    if coord is not None:
                        total += weight * self.at(*coord)
                out.append(total & 15)
        return CylinderMatrix(self.rows, self.cols, tuple(out))

    def to_rows(self) -> tuple[tuple[int, ...], ...]:
        return tuple(tuple(self.data[r*self.cols:(r+1)*self.cols])
                     for r in range(self.rows))

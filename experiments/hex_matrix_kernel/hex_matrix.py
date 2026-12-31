"""Native hexadecimal-symbol matrix kernel, v0.1.

The default arithmetic is the ring Z/16Z on symbols 0..15. Bitwise XOR
is a separate operation; GF(16) multiplication is deliberately not
silently substituted for ordinary hexadecimal integer multiplication.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Iterable

MASK = 0xF


def _nibble(value: int) -> int:
    value = int(value)
    if not 0 <= value <= MASK:
        raise ValueError("hex matrix symbols must be integers in [0, 15]")
    return value


@dataclass(frozen=True)
class HexMatrix:
    rows: int
    cols: int
    data: tuple[int, ...]

    def __post_init__(self) -> None:
        if self.rows < 1 or self.cols < 1:
            raise ValueError("matrix dimensions must be positive")
        if len(self.data) != self.rows * self.cols:
            raise ValueError("data length does not match matrix dimensions")
        object.__setattr__(self, "data", tuple(_nibble(v) for v in self.data))

    @classmethod
    def from_rows(cls, rows: Iterable[Iterable[int]]) -> "HexMatrix":
        materialized = [tuple(_nibble(v) for v in row) for row in rows]
        if not materialized or not materialized[0]:
            raise ValueError("matrix must not be empty")
        width = len(materialized[0])
        if any(len(row) != width for row in materialized):
            raise ValueError("matrix rows must have equal length")
        return cls(len(materialized), width,
                   tuple(value for row in materialized for value in row))

    @classmethod
    def zeros(cls, rows: int, cols: int) -> "HexMatrix":
        return cls(rows, cols, (0,) * (rows * cols))

    def at(self, row: int, col: int) -> int:
        if not (0 <= row < self.rows and 0 <= col < self.cols):
            raise IndexError("matrix coordinate out of range")
        return self.data[row * self.cols + col]

    def to_rows(self) -> tuple[tuple[int, ...], ...]:
        return tuple(tuple(self.data[r*self.cols:(r+1)*self.cols])
                     for r in range(self.rows))

    def to_hex_rows(self) -> tuple[str, ...]:
        return tuple("".join(format(v, "X") for v in row)
                     for row in self.to_rows())

    def add(self, other: "HexMatrix") -> "HexMatrix":
        self._same_shape(other)
        return HexMatrix(self.rows, self.cols,
                         tuple((a + b) & MASK for a, b in zip(self.data, other.data)))

    def multiply_elementwise(self, other: "HexMatrix") -> "HexMatrix":
        self._same_shape(other)
        return HexMatrix(self.rows, self.cols,
                         tuple((a * b) & MASK for a, b in zip(self.data, other.data)))

    def xor(self, other: "HexMatrix") -> "HexMatrix":
        self._same_shape(other)
        return HexMatrix(self.rows, self.cols,
                         tuple(a ^ b for a, b in zip(self.data, other.data)))

    def add_scalar(self, scalar: int) -> "HexMatrix":
        scalar = _nibble(scalar)
        return HexMatrix(self.rows, self.cols,
                         tuple((v + scalar) & MASK for v in self.data))

    def matmul(self, other: "HexMatrix") -> "HexMatrix":
        if self.cols != other.rows:
            raise ValueError("inner matrix dimensions must agree")
        out = []
        for r in range(self.rows):
            for c in range(other.cols):
                total = 0
                for k in range(self.cols):
                    total += self.at(r, k) * other.at(k, c)
                out.append(total & MASK)
        return HexMatrix(self.rows, other.cols, tuple(out))

    def transpose(self) -> "HexMatrix":
        return HexMatrix(self.cols, self.rows,
                         tuple(self.at(r, c)
                               for c in range(self.cols)
                               for r in range(self.rows)))

    def _same_shape(self, other: "HexMatrix") -> None:
        if (self.rows, self.cols) != (other.rows, other.cols):
            raise ValueError("matrix shapes must match")

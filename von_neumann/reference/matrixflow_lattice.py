"""Explicit MatrixFlow-style local truth lattice for binary arithmetic.

The local cell is indexed by three binary axes (A, B, carry-in) and exposes
two output planes (sum, carry-out). A four-bit group adds a fourth axis:
bit position. This is a transparent reference representation, not a claim
that a Python lookup is faster or that a physical circuit is clockless.
"""
from dataclasses import dataclass
from typing import Dict, Tuple

InputCoordinate = Tuple[int, int, int]
OutputCoordinate = Tuple[int, int]


@dataclass(frozen=True)
class FullAdderLattice:
    cells: Dict[InputCoordinate, OutputCoordinate]

    def evaluate(self, a: int, b: int, carry_in: int) -> OutputCoordinate:
        return self.cells[(a & 1, b & 1, carry_in & 1)]

    def output_planes(self) -> tuple[tuple[int, ...], tuple[int, ...]]:
        """Return sum and carry planes in lexicographic input-coordinate order."""
        coords = [(a, b, c) for a in range(2) for b in range(2) for c in range(2)]
        values = [self.cells[p] for p in coords]
        return tuple(v[0] for v in values), tuple(v[1] for v in values)


def build_full_adder_lattice() -> FullAdderLattice:
    cells: Dict[InputCoordinate, OutputCoordinate] = {}
    for a in range(2):
        for b in range(2):
            for carry_in in range(2):
                total = a + b + carry_in
                cells[(a, b, carry_in)] = (total & 1, (total >> 1) & 1)
    return FullAdderLattice(cells)


def compose_ripple4(a: int, b: int, carry_in: int = 0,
                    lattice: FullAdderLattice | None = None) -> tuple[int, int, tuple[InputCoordinate, ...]]:
    """Compose four local lattice cells along an explicit carry dependency."""
    cell = lattice or build_full_adder_lattice()
    a &= 0xF
    b &= 0xF
    carry = carry_in & 1
    result = 0
    path = []
    for bit in range(4):
        coord = ((a >> bit) & 1, (b >> bit) & 1, carry)
        path.append(coord)
        sum_bit, carry = cell.evaluate(*coord)
        result |= sum_bit << bit
    return result, carry, tuple(path)

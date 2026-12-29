"""MatrixFlow hierarchical 8x8-bit lattice reconstruction prototype.

Eight independent 64-bit basis lattices are selected by the eight bits of an
8-bit request. Selected lattices are XOR-composed to reconstruct one 8x8
output matrix. This deliberately tests a structured 256-output family, not
all 2**64 possible 64-bit matrices.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import random

WIDTH = 8
HEIGHT = 8
REQUEST_BITS = 8
OUTPUT_BITS = WIDTH * HEIGHT
OUTPUT_MASK = (1 << OUTPUT_BITS) - 1


def _independent_basis() -> tuple[int, ...]:
    """Create eight deterministic, linearly independent 64-bit lattices."""
    rng = random.Random(0x4D46584C)  # stable across Python/platform versions
    basis: list[int] = []
    pivots: dict[int, int] = {}
    while len(basis) < REQUEST_BITS:
        candidate = rng.getrandbits(OUTPUT_BITS)
        reduced = candidate
        for pivot in sorted(pivots, reverse=True):
            if (reduced >> pivot) & 1:
                reduced ^= pivots[pivot]
        if reduced == 0:
            continue
        pivot = reduced.bit_length() - 1
        pivots[pivot] = reduced
        basis.append(candidate)
    return tuple(basis)


@dataclass(frozen=True)
class Reconstruction:
    request: int
    output: int
    path: tuple[int, ...]
    matrix: tuple[tuple[int, ...], ...]

    @property
    def digest(self) -> str:
        return hashlib.sha256(self.output.to_bytes(8, "little")).hexdigest()


class MatrixFlowLattice:
    """Eight-level binary path controller with shared 64-bit basis cubes."""

    def __init__(self, basis: tuple[int, ...] | None = None):
        self.basis = basis if basis is not None else _independent_basis()
        if len(self.basis) != REQUEST_BITS:
            raise ValueError("exactly eight basis lattices are required")
        if any(type(v) is not int or v < 0 or v > OUTPUT_MASK for v in self.basis):
            raise ValueError("each basis lattice must be an unsigned 64-bit integer")
        if gf2_rank(self.basis, OUTPUT_BITS) != REQUEST_BITS:
            raise ValueError("basis lattices must be linearly independent")

    @property
    def stored_basis_bytes(self) -> int:
        return len(self.basis) * 8

    def reconstruct(self, request: int) -> Reconstruction:
        if type(request) is not int or not 0 <= request < (1 << REQUEST_BITS):
            raise ValueError("request must be an unsigned 8-bit integer")
        output = 0
        path: list[int] = []
        # One selector bit is consumed at each dimensional level.
        for level in range(REQUEST_BITS):
            decision = (request >> level) & 1
            path.append(decision)
            if decision:
                output ^= self.basis[level]
        rows = tuple(
            tuple((output >> (row * WIDTH + col)) & 1 for col in range(WIDTH))
            for row in range(HEIGHT)
        )
        return Reconstruction(request, output, tuple(path), rows)

    def enumerate_all(self) -> tuple[Reconstruction, ...]:
        return tuple(self.reconstruct(request) for request in range(1 << REQUEST_BITS))


def gf2_rank(values: tuple[int, ...] | list[int], width: int = OUTPUT_BITS) -> int:
    """Return binary matrix rank using XOR Gaussian elimination."""
    pivots: dict[int, int] = {}
    for value in values:
        row = value & ((1 << width) - 1)
        for pivot in sorted(pivots, reverse=True):
            if (row >> pivot) & 1:
                row ^= pivots[pivot]
        if row:
            pivot = row.bit_length() - 1
            pivots[pivot] = row
    return len(pivots)


def benchmark_summary() -> dict[str, int | str]:
    engine = MatrixFlowLattice()
    outputs = engine.enumerate_all()
    unique = len({item.output for item in outputs})
    baseline_bytes = len(outputs) * 8
    return {
        "requests": len(outputs),
        "unique_outputs": unique,
        "basis_lattices": len(engine.basis),
        "basis_storage_bytes": engine.stored_basis_bytes,
        "stored_output_table_bytes": baseline_bytes,
        "basis_storage_reduction": baseline_bytes // engine.stored_basis_bytes,
        "gf2_rank": gf2_rank(engine.basis),
        "all_outputs_64_bit": int(all(0 <= item.output <= OUTPUT_MASK for item in outputs)),
        "first_output_sha256": outputs[0].digest,
        "last_output_sha256": outputs[-1].digest,
    }


if __name__ == "__main__":
    for key, value in benchmark_summary().items():
        print(f"{key}={value}")

"""Small exact tensor-network primitives for MatrixFlow R&D.

Indices are named legs. A repeated index between two tensors is contracted
using an exact sum over its shared dimension. This deliberately starts with
NumPy as a transparent reference backend, not an optimized runtime.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np


@dataclass(frozen=True)
class Tensor:
    data: np.ndarray
    indices: tuple[str, ...]

    def __post_init__(self) -> None:
        data = np.asarray(self.data)
        if data.ndim != len(self.indices):
            raise ValueError("tensor rank must equal number of indices")
        if len(set(self.indices)) != len(self.indices):
            raise ValueError("indices within a tensor must be unique")
        object.__setattr__(self, "data", data)

    @property
    def dimensions(self) -> dict[str, int]:
        return dict(zip(self.indices, self.data.shape))


def boolean_gate(name: str) -> Tensor:
    """Return a rank-3 truth tensor with legs (a, b, out), as applicable."""
    name = name.upper()
    if name in {"AND", "XOR", "OR", "NAND"}:
        values = np.zeros((2, 2, 2), dtype=np.int8)
        for a in (0, 1):
            for b in (0, 1):
                out = {
                    "AND": a & b,
                    "OR": a | b,
                    "XOR": a ^ b,
                    "NAND": 1 ^ (a & b),
                }[name]
                values[a, b, out] = 1
        return Tensor(values, ("a", "b", "out"))
    if name == "NOT":
        values = np.zeros((2, 2), dtype=np.int8)
        for a in (0, 1):
            values[a, 1 ^ a] = 1
        return Tensor(values, ("a", "out"))
    if name == "COPY":
        values = np.zeros((2, 2, 2), dtype=np.int8)
        for a in (0, 1):
            values[a, a, a] = 1
        return Tensor(values, ("in", "out0", "out1"))
    raise ValueError(f"unsupported Boolean gate: {name}")


def contract(left: Tensor, right: Tensor) -> Tensor:
    """Contract every shared index, preserving unshared indices in input order."""
    shared = [idx for idx in left.indices if idx in right.indices]
    for idx in shared:
        if left.dimensions[idx] != right.dimensions[idx]:
            raise ValueError(f"dimension mismatch on index {idx!r}")
    axes_left = [left.indices.index(idx) for idx in shared]
    axes_right = [right.indices.index(idx) for idx in shared]
    data = np.tensordot(left.data, right.data, axes=(axes_left, axes_right))
    indices = tuple(i for i in left.indices if i not in shared) + tuple(
        i for i in right.indices if i not in shared
    )
    return Tensor(data, indices)


def contract_all(tensors: Iterable[Tensor]) -> Tensor:
    items = list(tensors)
    if not items:
        raise ValueError("at least one tensor is required")
    result = items.pop(0)
    for item in items:
        result = contract(result, item)
    return result

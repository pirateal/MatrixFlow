"""Exact small ZH-inspired tensor generators and local rewrite rules.

The implemented subset is phase-free and uses an explicit unnormalised
Boolean convention for spiders. It is not a complete ZH-calculus engine.
"""
from __future__ import annotations

from itertools import product

import numpy as np

from mftn import Tensor, contract


def spider(color: str, indices: tuple[str, ...]) -> Tensor:
    """Create a phase-free Z or X spider tensor.

    Z spider: all legs carry the same bit.
    X spider: the XOR of all leg bits is zero (unnormalised convention).
    """
    color = color.upper()
    if len(set(indices)) != len(indices):
        raise ValueError("spider indices must be unique")
    rank = len(indices)
    if color not in {"Z", "X"}:
        raise ValueError("spider color must be Z or X")
    if rank == 0:
        return Tensor(np.asarray(2 if color == "Z" else 1, dtype=np.int8), ())
    data = np.zeros((2,) * rank, dtype=np.int8)
    if color == "Z":
        data[(0,) * rank] = 1
        data[(1,) * rank] = 1
    else:
        for bits in product((0, 1), repeat=rank):
            if sum(bits) % 2 == 0:
                data[bits] = 1
    return Tensor(data, tuple(indices))


def h_box(indices: tuple[str, ...]) -> Tensor:
    """Create an H-box: all entries +1 except the all-ones entry -1."""
    if len(set(indices)) != len(indices):
        raise ValueError("H-box indices must be unique")
    data = np.ones((2,) * len(indices), dtype=np.int8)
    data[(1,) * len(indices)] = -1
    return Tensor(data, tuple(indices))


def hadamard(indices: tuple[str, str] = ("in", "out")) -> Tensor:
    """Return the normalized 2-leg Hadamard tensor."""
    if len(indices) != 2:
        raise ValueError("Hadamard requires exactly two indices")
    return Tensor(
        np.asarray([[1.0, 1.0], [1.0, -1.0]], dtype=np.float64) / np.sqrt(2.0),
        tuple(indices),
    )


def fuse_spiders(left: Tensor, right: Tensor, shared_index: str, color: str) -> Tensor:
    """Fuse same-color phase-free spiders over exactly one shared leg.

    The function validates that both inputs are canonical spiders of the
    requested color, contracts the connecting leg, and checks the result
    against the canonical fused spider before returning it.
    """
    color = color.upper()
    if color not in {"Z", "X"}:
        raise ValueError("spider color must be Z or X")
    if shared_index not in left.indices or shared_index not in right.indices:
        raise ValueError("shared index must occur in both spiders")
    if [i for i in left.indices if i in right.indices] != [shared_index]:
        raise ValueError("spider fusion requires exactly one shared index")
    if not np.array_equal(left.data, spider(color, left.indices).data):
        raise ValueError("left tensor is not the requested canonical spider")
    if not np.array_equal(right.data, spider(color, right.indices).data):
        raise ValueError("right tensor is not the requested canonical spider")
    result = contract(left, right)
    expected = spider(color, result.indices)
    if not np.array_equal(result.data, expected.data):
        raise AssertionError("spider fusion identity failed exact tensor check")
    return result

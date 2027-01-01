"""Exact small ZH-inspired tensor generators and local rewrite rules.

The implemented subset is phase-free and uses an explicit unnormalised
Boolean convention for spiders. It is not a complete ZH-calculus engine.
"""
from __future__ import annotations

from itertools import product

import numpy as np

from mftn import Tensor, contract, contract_all


def spider(color: str, indices: tuple[str, ...], phase: int = 0) -> Tensor:
    """Create a real phase-0/phase-pi Z or X spider tensor.

    Z spider: all legs carry the same bit; phase=1 negates the all-ones entry.
    X spider: XOR of all leg bits equals phase (unnormalised convention).
    """
    color = color.upper()
    if len(set(indices)) != len(indices):
        raise ValueError("spider indices must be unique")
    if phase not in (0, 1):
        raise ValueError("phase must be 0 (zero) or 1 (pi)")
    rank = len(indices)
    if color not in {"Z", "X"}:
        raise ValueError("spider color must be Z or X")
    if rank == 0:
        scalar = (2 if color == "Z" else 1) if phase == 0 else 0
        return Tensor(np.asarray(scalar, dtype=np.int8), ())
    data = np.zeros((2,) * rank, dtype=np.int8)
    if color == "Z":
        data[(0,) * rank] = 1
        data[(1,) * rank] = -1 if phase else 1
    else:
        for bits in product((0, 1), repeat=rank):
            if sum(bits) % 2 == phase:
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


def fuse_spiders(
    left: Tensor, right: Tensor, shared_index: str, color: str,
    left_phase: int = 0, right_phase: int = 0,
) -> Tensor:
    """Fuse same-color 0/pi spiders over exactly one shared leg.

    Phases add modulo two. Both inputs and the result are checked against
    canonical tensors, so an invalid rewrite cannot silently proceed.
    """
    color = color.upper()
    if color not in {"Z", "X"}:
        raise ValueError("spider color must be Z or X")
    if left_phase not in (0, 1) or right_phase not in (0, 1):
        raise ValueError("spider phases must be 0 or 1")
    if shared_index not in left.indices or shared_index not in right.indices:
        raise ValueError("shared index must occur in both spiders")
    if [i for i in left.indices if i in right.indices] != [shared_index]:
        raise ValueError("spider fusion requires exactly one shared index")
    if not np.array_equal(left.data, spider(color, left.indices, left_phase).data):
        raise ValueError("left tensor is not the requested canonical spider")
    if not np.array_equal(right.data, spider(color, right.indices, right_phase).data):
        raise ValueError("right tensor is not the requested canonical spider")
    result = contract(left, right)
    expected = spider(color, result.indices, (left_phase + right_phase) % 2)
    if not np.array_equal(result.data, expected.data):
        raise AssertionError("spider fusion identity failed exact tensor check")
    return result


def z_spider_hadamard_conjugate(
    indices: tuple[str, ...], phase: int = 0
) -> Tensor:
    """Build H-box-conjugated Z spider, exactly equal to 2 times an X spider.

    H-box rank-two tensors are unnormalised Hadamard matrices. Consequently
    conjugating every leg yields a global scalar factor of two.
    """
    internal = tuple(f"__zh_internal_{i}" for i in range(len(indices)))
    while set(internal) & set(indices):
        internal = tuple("_" + name for name in internal)
    network = [spider("Z", internal, phase)]
    network.extend(
        h_box((internal[i], indices[i])) for i in range(len(indices))
    )
    result = contract_all(network)
    expected = spider("X", indices, phase)
    if not np.array_equal(result.data, 2 * expected.data):
        raise AssertionError("Hadamard color-change identity failed")
    return result

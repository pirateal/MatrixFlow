"""Exact and error-bounded tensor-train (MPS) decomposition utilities."""
from __future__ import annotations

from dataclasses import dataclass
from math import prod

import numpy as np


@dataclass(frozen=True)
class TensorTrain:
    shape: tuple[int, ...]
    cores: tuple[np.ndarray, ...]
    discarded_frobenius_bound: float

    @property
    def storage_elements(self) -> int:
        return sum(core.size for core in self.cores)

    @property
    def max_bond_dimension(self) -> int:
        return max((core.shape[2] for core in self.cores[:-1]), default=1)

    @property
    def dense_elements(self) -> int:
        return prod(self.shape)


def decompose(
    tensor: np.ndarray,
    *,
    max_bond_dim: int | None = None,
    relative_cutoff: float = 0.0,
) -> TensorTrain:
    """Decompose a dense tensor using sequential TT-SVD.

    With no truncation, reconstruction is exact up to floating-point SVD
    roundoff. If truncation is requested, discarded singular-value norms are
    accumulated into a conservative Frobenius-error bound.
    """
    data = np.asarray(tensor)
    if data.ndim < 1:
        raise ValueError("tensor train requires at least one dimension")
    if any(dim < 1 for dim in data.shape):
        raise ValueError("tensor dimensions must be non-zero")
    if max_bond_dim is not None and max_bond_dim < 1:
        raise ValueError("max_bond_dim must be positive")
    if not 0.0 <= relative_cutoff < 1.0:
        raise ValueError("relative_cutoff must be in [0, 1)")

    shape = tuple(int(dim) for dim in data.shape)
    if data.ndim == 1:
        return TensorTrain(
            shape,
            (data.reshape(1, shape[0], 1).copy(),),
            0.0,
        )

    remainder = data
    left_rank = 1
    cores = []
    discarded_sq = 0.0

    for axis, dimension in enumerate(shape[:-1]):
        matrix = remainder.reshape(left_rank * dimension, -1)
        u, singular_values, vh = np.linalg.svd(matrix, full_matrices=False)
        rank_limit = len(singular_values)
        if max_bond_dim is not None:
            rank_limit = min(rank_limit, max_bond_dim)
        rank = rank_limit
        if relative_cutoff:
            total_norm = np.linalg.norm(singular_values)
            for candidate in range(1, rank_limit + 1):
                tail_norm = np.linalg.norm(singular_values[candidate:])
                if tail_norm <= relative_cutoff * total_norm:
                    rank = candidate
                    break

        discarded_sq += float(np.dot(
            singular_values[rank:], singular_values[rank:]
        ))
        cores.append(u[:, :rank].reshape(left_rank, dimension, rank))
        remainder = singular_values[:rank, None] * vh[:rank, :]
        left_rank = rank

    cores.append(remainder.reshape(left_rank, shape[-1], 1))
    return TensorTrain(shape, tuple(cores), float(np.sqrt(discarded_sq)))


def reconstruct(train: TensorTrain) -> np.ndarray:
    """Reconstruct a dense tensor from TT cores."""
    if not train.cores or len(train.cores) != len(train.shape):
        raise ValueError("TT core count must match tensor rank")
    if train.cores[0].shape[0] != 1 or train.cores[-1].shape[2] != 1:
        raise ValueError("TT boundary ranks must be one")

    result = train.cores[0][0, :, :]
    for previous, core in zip(train.cores, train.cores[1:]):
        if previous.shape[2] != core.shape[0]:
            raise ValueError("adjacent TT bond dimensions do not match")
        result = np.tensordot(result, core, axes=([-1], [0]))
    if tuple(result.shape[:-1]) != train.shape or result.shape[-1] != 1:
        raise ValueError("TT core dimensions do not match declared tensor shape")
    return result[..., 0]

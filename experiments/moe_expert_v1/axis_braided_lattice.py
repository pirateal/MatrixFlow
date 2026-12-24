"""Axis-braided 4D Tucker lattice with nonlinear cross-axis feedback.

Research reference implementation. NumPy CPU only; not a speedup claim.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np


def _mode_product(x: np.ndarray, matrix: np.ndarray, mode: int) -> np.ndarray:
    y = np.tensordot(matrix, x, axes=(1, mode))
    return np.moveaxis(y, 0, mode)


def _unfold(x: np.ndarray, mode: int) -> np.ndarray:
    return np.moveaxis(x, mode, 0).reshape(x.shape[mode], -1)


@dataclass
class AxisBraidedWeights:
    factors: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    core: np.ndarray
    original_shape: tuple[int, int, int, int]
    ranks: tuple[int, int, int, int]

    @property
    def storage_bytes(self) -> int:
        return sum(x.nbytes for x in self.factors) + self.core.nbytes

    @property
    def dense_bytes(self) -> int:
        return int(np.prod(self.original_shape)) * 4

    def reconstruct(self) -> np.ndarray:
        w = self.core
        for mode, factor in enumerate(self.factors):
            w = _mode_product(w, factor, mode)
        return w

    @classmethod
    def fit(cls, weight: np.ndarray, ranks: tuple[int, int, int, int]) -> "AxisBraidedWeights":
        w = np.asarray(weight, dtype=np.float32)
        if w.ndim != 4:
            raise ValueError("weight must be a 4D tensor [out_cell,in_cell,out_local,in_local]")
        if len(ranks) != 4 or any(r < 1 or r > n for r, n in zip(ranks, w.shape)):
            raise ValueError("each Tucker rank must be in [1, corresponding mode size]")
        factors = []
        for mode, rank in enumerate(ranks):
            u, _, _ = np.linalg.svd(_unfold(w, mode), full_matrices=False)
            factors.append(u[:, :rank].astype(np.float32, copy=False))
        core = w
        for mode, factor in enumerate(factors):
            core = _mode_product(core, factor.T, mode)
        return cls(tuple(factors), np.ascontiguousarray(core, dtype=np.float32), tuple(w.shape), tuple(ranks))

    def project(self, x: np.ndarray) -> np.ndarray:
        """Contract 4D lattice without reconstructing dense weights.

        x: [batch, in_cell, in_local] -> [batch, out_cell, out_local].
        """
        x = np.asarray(x, dtype=np.float32)
        if x.ndim != 3 or x.shape[1:] != (self.original_shape[1], self.original_shape[3]):
            raise ValueError("input must have shape [batch, in_cell, in_local]")
        fi, fl = self.factors[1], self.factors[3]
        z = np.einsum("xiq,ib,qd->xbd", x, fi, fl, optimize=True)
        h = np.einsum("abcd,xbd->xac", self.core, z, optimize=True)
        return np.einsum("oa,xac,pc->xop", self.factors[0], h, self.factors[2], optimize=True)


class AxisBraidedCell:
    """Tucker contraction + cross-axis multiplicative gate + recurrent state."""
    def __init__(self, weights: AxisBraidedWeights, interaction_gain: float = 0.15,
                 feedback: float = 0.20, relaxation: float = 0.5):
        if interaction_gain < 0 or not 0 <= feedback < 1 or not 0 < relaxation <= 1:
            raise ValueError("invalid interaction/feedback/relaxation parameter")
        self.weights = weights
        self.interaction_gain = float(interaction_gain)
        self.feedback = float(feedback)
        self.relaxation = float(relaxation)
        self.state: np.ndarray | None = None

    def step(self, x: np.ndarray, reset: bool = False) -> np.ndarray:
        linear = self.weights.project(x)
        # Coarse summaries along the two input axes braid into fine output cells.
        cell_summary = np.mean(x, axis=2, keepdims=True)
        feature_summary = np.mean(x, axis=1, keepdims=True)
        coarse_energy = np.mean(cell_summary, axis=1, keepdims=True) * np.mean(feature_summary, axis=2, keepdims=True)
        candidate = linear + self.interaction_gain * np.tanh(linear * coarse_energy)
        if self.state is None or reset or self.state.shape != candidate.shape:
            self.state = np.zeros_like(candidate)
        target = np.tanh(candidate + self.feedback * self.state)
        self.state = self.state + self.relaxation * (target - self.state)
        return self.state.copy()


def make_structured_weight(shape=(12, 10, 8, 6), rank=3, seed=7) -> np.ndarray:
    """Controlled low-multilinear-rank tensor plus a weak cross-axis term."""
    rng = np.random.default_rng(seed)
    factors = [rng.normal(size=(n, rank)).astype(np.float32) / np.sqrt(rank) for n in shape]
    core = rng.normal(size=(rank,) * 4).astype(np.float32) / 2
    w = core
    for mode, factor in enumerate(factors):
        w = _mode_product(w, factor, mode)
    interaction = (rng.normal(size=(shape[0], 1, shape[2], 1)).astype(np.float32)
                   * rng.normal(size=(1, shape[1], 1, shape[3])).astype(np.float32))
    return (w + 0.025 * interaction).astype(np.float32)

"""Six-axis CP lattice with latent cross-rank braid (NumPy CPU reference)."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np


def _khatri_rao(factors: list[np.ndarray], rank: int) -> np.ndarray:
    out = factors[0]
    for factor in factors[1:]:
        out = (out[:, None, :] * factor[None, :, :]).reshape(-1, rank)
    return out


def cp_reconstruct(factors: list[np.ndarray]) -> np.ndarray:
    rank = factors[0].shape[1]
    shape = tuple(f.shape[0] for f in factors)
    tensor = np.zeros(shape, dtype=np.float64)
    for r in range(rank):
        term = factors[0][:, r]
        for factor in factors[1:]:
            term = np.multiply.outer(term, factor[:, r])
        tensor += term
    return tensor


def cp_als(tensor: np.ndarray, rank: int, iterations: int = 100,
           seed: int = 0, ridge: float = 1e-8) -> tuple[list[np.ndarray], list[float]]:
    """Basic deterministic CP-ALS; factors are FP64 during fitting."""
    x = np.asarray(tensor, dtype=np.float64)
    if x.ndim < 2 or rank < 1 or iterations < 1:
        raise ValueError("tensor must be >=2D; rank and iterations must be positive")
    rng = np.random.default_rng(seed)
    factors = [rng.normal(size=(n, rank)) / np.sqrt(rank) for n in x.shape]
    norm_x = np.linalg.norm(x) + 1e-30
    history = []
    for _ in range(iterations):
        for mode in range(x.ndim):
            others = [factors[i] for i in range(x.ndim) if i != mode]
            kr = _khatri_rao(others, rank)
            unfolded = np.moveaxis(x, mode, 0).reshape(x.shape[mode], -1)
            mttkrp = unfolded @ kr
            gram = np.ones((rank, rank), dtype=np.float64)
            for f in others:
                gram *= f.T @ f
            gram.flat[::rank + 1] += ridge
            factors[mode] = mttkrp @ np.linalg.pinv(gram, hermitian=True)
        for mode in range(1, x.ndim):
            norms = np.linalg.norm(factors[mode], axis=0)
            norms = np.maximum(norms, 1e-15)
            factors[mode] /= norms
            factors[0] *= norms
        approx = cp_reconstruct(factors)
        history.append(float(np.linalg.norm(x - approx) / norm_x))
    return [f.astype(np.float32) for f in factors], history


@dataclass
class SixAxisCPWeights:
    factors: tuple[np.ndarray, ...]
    shape: tuple[int, ...]
    fit_error: float

    @property
    def rank(self) -> int:
        return self.factors[0].shape[1]

    @property
    def storage_bytes(self) -> int:
        return sum(f.nbytes for f in self.factors)

    @property
    def dense_bytes(self) -> int:
        return int(np.prod(self.shape)) * 4

    def reconstruct(self) -> np.ndarray:
        return cp_reconstruct(list(self.factors)).astype(np.float32)

    @classmethod
    def fit(cls, weight: np.ndarray, rank: int, iterations: int = 100,
            seed: int = 0) -> "SixAxisCPWeights":
        w = np.asarray(weight, dtype=np.float32)
        if w.ndim != 6:
            raise ValueError("weight must have six axes [O0,I0,O1,I1,O2,I2]")
        if rank < 1 or any(rank > n for n in w.shape):
            raise ValueError("rank must be positive and no larger than any axis")
        factors, history = cp_als(w, rank, iterations, seed)
        return cls(tuple(factors), tuple(w.shape), history[-1])

    def project(self, x: np.ndarray) -> np.ndarray:
        """Apply W without reconstructing it. x=[batch,I0,I1,I2]."""
        x = np.asarray(x, dtype=np.float32)
        expected = (self.shape[1], self.shape[3], self.shape[5])
        if x.ndim != 4 or x.shape[1:] != expected:
            raise ValueError(f"input must have shape [batch, {expected}]")
        latent = np.einsum("bijk,ir,jr,kr->br", x, self.factors[1],
                           self.factors[3], self.factors[5], optimize=True)
        return np.einsum("br,or,pr,sr->bops", latent, self.factors[0],
                         self.factors[2], self.factors[4], optimize=True)


class SixAxisBraidCell:
    """Nonlinear output braid with bounded recurrent feedback."""
    def __init__(self, weights: SixAxisCPWeights, braid_gain: float = 0.12,
                 feedback: float = 0.15, relaxation: float = 0.5):
        if braid_gain < 0 or not 0 <= feedback < 1 or not 0 < relaxation <= 1:
            raise ValueError("invalid braid/feedback/relaxation value")
        self.weights = weights
        self.braid_gain = braid_gain
        self.feedback = feedback
        self.relaxation = relaxation
        self.state = None

    def step(self, x: np.ndarray, reset: bool = False) -> np.ndarray:
        y = self.weights.project(x)
        scale = np.mean(y, axis=(1, 2, 3), keepdims=True)
        braided = y + self.braid_gain * np.tanh(y * scale)
        if self.state is None or reset or self.state.shape != braided.shape:
            self.state = np.zeros_like(braided)
        target = np.tanh(braided + self.feedback * self.state)
        self.state += self.relaxation * (target - self.state)
        return self.state.copy()


def make_cp_tensor(shape=(6, 5, 4, 3, 3, 2), rank=3, seed=7):
    rng = np.random.default_rng(seed)
    factors = [rng.normal(size=(n, rank)).astype(np.float32) / np.sqrt(n)
               for n in shape]
    return cp_reconstruct(factors).astype(np.float32), factors

"""Pass 3b: edge-list implementation of the same contractive feedback lattice.

This is a representation/kernel comparison, not a different model:
the CSR-like edge list is built from the exact same dense G matrix.
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from dataclasses import asdict, dataclass

import numpy as np

from nonlinear_feedback_lattice import (
    make_ring_lattice, solve_fixed_point, spectral_norm,
)


@dataclass(frozen=True)
class SparseFeedbackResult:
    batch: int
    state_dim: int
    local_radius: int
    edges: int
    dense_macs: int
    sparse_macs: int
    recurrent_arithmetic_reduction: float
    dense_g_bytes: int
    csr_bytes: int
    dense_median_ms: float
    sparse_median_ms: float
    measured_sparse_speedup: float
    dense_sparse_max_error: float
    dense_iterations: int
    sparse_iterations: int
    dense_estimated_bytes_per_iteration: int
    sparse_estimated_bytes_per_iteration: int


def to_csr(g: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert square matrix to CSR arrays (row_ptr, col_idx, values)."""
    if g.ndim != 2 or g.shape[0] != g.shape[1]:
        raise ValueError("g must be square")
    n = g.shape[0]
    row_ptr = [0]
    columns: list[int] = []
    values: list[float] = []
    for row in range(n):
        cols = np.flatnonzero(g[row])
        columns.extend(int(c) for c in cols)
        values.extend(float(g[row, c]) for c in cols)
        row_ptr.append(len(columns))
    return (
        np.asarray(row_ptr, dtype=np.int32),
        np.asarray(columns, dtype=np.int32),
        np.asarray(values, dtype=np.float32),
    )


def sparse_step(state: np.ndarray, row_ptr: np.ndarray,
                col_idx: np.ndarray, values: np.ndarray,
                drive: np.ndarray) -> np.ndarray:
    """Compute tanh(G@state + drive) using CSR rows and batched gathers."""
    batch, n = state.shape
    out = np.empty((batch, n), dtype=np.float32)
    for row in range(n):
        lo, hi = int(row_ptr[row]), int(row_ptr[row + 1])
        if lo == hi:
            recurrent = np.zeros(batch, dtype=np.float32)
        else:
            recurrent = state[:, col_idx[lo:hi]] @ values[lo:hi]
        out[:, row] = np.tanh(recurrent + drive[:, row])
    return out


def solve_sparse(g: np.ndarray, row_ptr: np.ndarray, col_idx: np.ndarray,
                 values: np.ndarray, drive: np.ndarray,
                 tolerance: float = 1e-6,
                 max_iterations: int = 1000) -> tuple[np.ndarray, int, float]:
    if spectral_norm(g) >= 1.0:
        raise ValueError("contractive solver requires ||G||_2 < 1")
    if tolerance <= 0 or max_iterations <= 0:
        raise ValueError("tolerance and max_iterations must be positive")
    state = np.zeros_like(drive, dtype=np.float32)
    residual = float("inf")
    for iteration in range(1, max_iterations + 1):
        updated = sparse_step(state, row_ptr, col_idx, values, drive)
        residual = float(np.max(np.abs(updated - state)))
        state = updated
        if residual <= tolerance:
            return state, iteration, residual
    raise RuntimeError(f"sparse solver did not converge; residual={residual:.6g}")


def run_experiment(batch: int = 8, input_dim: int = 32,
                   state_dim: int = 64, output_dim: int = 16,
                   local_radius: int = 2, coupling: float = 0.72,
                   tolerance: float = 1e-6, repeats: int = 9,
                   seed: int = 37) -> SparseFeedbackResult:
    if min(batch, input_dim, state_dim, output_dim, repeats) <= 0:
        raise ValueError("dimensions and repeats must be positive")
    if local_radius < 0 or local_radius >= state_dim:
        raise ValueError("local_radius must be in [0, state_dim)")
    if not 0.0 < coupling < 1.0:
        raise ValueError("coupling must be between zero and one")

    rng = np.random.default_rng(seed)
    g = make_ring_lattice(state_dim, local_radius, coupling, seed + 1)
    row_ptr, col_idx, values = to_csr(g)
    u = rng.standard_normal((state_dim, input_dim), dtype=np.float32)
    v = rng.standard_normal((output_dim, state_dim), dtype=np.float32)
    x = rng.standard_normal((batch, input_dim), dtype=np.float32)

    def dense_inference() -> tuple[np.ndarray, int]:
        drive = x @ u.T
        state, iterations, _ = solve_fixed_point(g, drive, tolerance)
        return state @ v.T, iterations

    def sparse_inference() -> tuple[np.ndarray, int]:
        drive = x @ u.T
        state, iterations, _ = solve_sparse(
            g, row_ptr, col_idx, values, drive, tolerance
        )
        return state @ v.T, iterations

    dense_output, dense_iterations = dense_inference()
    sparse_output, sparse_iterations = sparse_inference()
    error = float(np.max(np.abs(dense_output - sparse_output)))

    for _ in range(2):
        dense_inference()
        sparse_inference()
    dense_times: list[float] = []
    sparse_times: list[float] = []
    for _ in range(repeats):
        start = time.perf_counter()
        dense_inference()
        dense_times.append((time.perf_counter() - start) * 1000.0)
        start = time.perf_counter()
        sparse_inference()
        sparse_times.append((time.perf_counter() - start) * 1000.0)

    edges = int(values.size)
    dense_macs = batch * state_dim * state_dim * dense_iterations
    sparse_macs = batch * edges * sparse_iterations
    dense_g_bytes = state_dim * state_dim * 4
    csr_bytes = int(row_ptr.nbytes + col_idx.nbytes + values.nbytes)
    dense_bytes_iter = dense_g_bytes + batch * state_dim * 8
    sparse_bytes_iter = int(
        csr_bytes + edges * batch * 4 + batch * state_dim * 8
    )
    dense_ms = statistics.median(dense_times)
    sparse_ms = statistics.median(sparse_times)

    return SparseFeedbackResult(
        batch=batch, state_dim=state_dim, local_radius=local_radius,
        edges=edges, dense_macs=dense_macs, sparse_macs=sparse_macs,
        recurrent_arithmetic_reduction=(
            dense_macs / sparse_macs if sparse_macs else float("inf")
        ),
        dense_g_bytes=dense_g_bytes, csr_bytes=csr_bytes,
        dense_median_ms=dense_ms, sparse_median_ms=sparse_ms,
        measured_sparse_speedup=dense_ms / sparse_ms if sparse_ms else float("inf"),
        dense_sparse_max_error=error,
        dense_iterations=dense_iterations, sparse_iterations=sparse_iterations,
        dense_estimated_bytes_per_iteration=dense_bytes_iter,
        sparse_estimated_bytes_per_iteration=sparse_bytes_iter,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--state-dim", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=9)
    args = parser.parse_args()
    if args.smoke:
        result = run_experiment(batch=2, input_dim=7, state_dim=8,
                                output_dim=3, local_radius=1,
                                tolerance=1e-5, repeats=2)
    else:
        result = run_experiment(state_dim=args.state_dim, repeats=args.repeats)
    print(json.dumps(asdict(result), indent=2))
    if result.dense_sparse_max_error > 1e-4:
        raise SystemExit("FAIL: sparse and dense feedback outputs differ")


if __name__ == "__main__":
    main()

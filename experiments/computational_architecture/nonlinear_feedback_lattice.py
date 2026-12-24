"""Pass 3: contractive nonlinear feedback lattice.

State update:
    s[t+1] = tanh(G @ s[t] + U @ x)

The input drive U@x is computed once and reused at every iteration.
If ||G||_2 < 1, tanh's 1-Lipschitz property makes the update a
contraction, giving a unique fixed point and convergence from any
initial state. This is an iterative dynamical system, not zero-cycle
computation: each update has a real arithmetic and memory cost.
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class FeedbackResult:
    batch: int
    input_dim: int
    state_dim: int
    output_dim: int
    spectral_norm_g: float
    iterations: int
    max_fixed_point_residual: float
    max_reference_output_error: float
    input_projection_macs: int
    recurrent_macs_per_iteration: int
    readout_macs: int
    total_macs: int
    parameter_elements: int
    state_elements: int
    median_latency_ms: float


def spectral_norm(matrix: np.ndarray) -> float:
    return float(np.linalg.norm(matrix, ord=2))


def make_ring_lattice(state_dim: int, local_radius: int = 1,
                      coupling: float = 0.35, seed: int = 41) -> np.ndarray:
    """Create a directed local ring coupling and scale it contractively."""
    if state_dim <= 0 or local_radius < 0:
        raise ValueError("state_dim must be positive and local_radius nonnegative")
    rng = np.random.default_rng(seed)
    g = np.zeros((state_dim, state_dim), dtype=np.float32)
    for i in range(state_dim):
        for offset in range(-local_radius, local_radius + 1):
            j = (i + offset) % state_dim
            g[i, j] = rng.uniform(-1.0, 1.0)
    norm = spectral_norm(g)
    if norm:
        g *= np.float32(coupling / norm)
    return g


def feedback_step(state: np.ndarray, g: np.ndarray,
                  drive: np.ndarray) -> np.ndarray:
    return np.tanh(state @ g.T + drive).astype(np.float32, copy=False)


def solve_fixed_point(g: np.ndarray, drive: np.ndarray,
                      tolerance: float = 1e-6,
                      max_iterations: int = 1000) -> tuple[np.ndarray, int, float]:
    if g.ndim != 2 or g.shape[0] != g.shape[1]:
        raise ValueError("g must be square")
    if drive.ndim != 2 or drive.shape[1] != g.shape[0]:
        raise ValueError("drive must have shape [batch, state_dim]")
    if tolerance <= 0 or max_iterations <= 0:
        raise ValueError("tolerance and max_iterations must be positive")
    norm = spectral_norm(g)
    if norm >= 1.0:
        raise ValueError(f"contractive solver requires ||G||_2 < 1; got {norm:.6f}")

    state = np.zeros_like(drive, dtype=np.float32)
    residual = float("inf")
    for iteration in range(1, max_iterations + 1):
        updated = feedback_step(state, g, drive)
        residual = float(np.max(np.abs(updated - state)))
        state = updated
        if residual <= tolerance:
            return state, iteration, residual
    raise RuntimeError(
        f"fixed point did not reach tolerance {tolerance}; "
        f"last residual={residual:.6g} after {max_iterations} iterations"
    )


def run_experiment(batch: int = 8, input_dim: int = 24,
                   state_dim: int = 32, output_dim: int = 12,
                   local_radius: int = 2, coupling: float = 0.72,
                   tolerance: float = 1e-6, repeats: int = 7,
                   seed: int = 13) -> FeedbackResult:
    dims = (batch, input_dim, state_dim, output_dim, repeats)
    if min(dims) <= 0:
        raise ValueError("dimensions and repeats must be positive")
    if local_radius >= state_dim:
        raise ValueError("local_radius must be smaller than state_dim")
    if not 0.0 < coupling < 1.0:
        raise ValueError("coupling must be between zero and one")

    rng = np.random.default_rng(seed)
    g = make_ring_lattice(state_dim, local_radius, coupling, seed + 1)
    u = rng.standard_normal((state_dim, input_dim), dtype=np.float32)
    readout = rng.standard_normal((output_dim, state_dim), dtype=np.float32)
    x = rng.standard_normal((batch, input_dim), dtype=np.float32)

    # Shared input drive is paid for once, not once per feedback iteration.
    drive = x @ u.T
    state, iterations, residual = solve_fixed_point(g, drive, tolerance)
    output = state @ readout.T

    # Float32 has a finite residual floor; use a materially tighter but
    # representable tolerance for the independent reference iteration.
    reference_tolerance = max(tolerance * 0.1, 2e-7)
    reference, _, _ = solve_fixed_point(g, drive, reference_tolerance)
    reference_output = reference @ readout.T
    output_error = float(np.max(np.abs(output - reference_output)))

    timings = []
    for _ in range(2):
        warm_drive = x @ u.T
        warm_state, _, _ = solve_fixed_point(g, warm_drive, tolerance)
        warm_state @ readout.T
    for _ in range(repeats):
        start = time.perf_counter()
        timed_drive = x @ u.T
        s, _, _ = solve_fixed_point(g, timed_drive, tolerance)
        s @ readout.T
        timings.append((time.perf_counter() - start) * 1000.0)

    input_macs = batch * state_dim * input_dim
    recurrent_per_iteration = batch * state_dim * state_dim
    readout_macs = batch * output_dim * state_dim
    total_macs = input_macs + iterations * recurrent_per_iteration + readout_macs
    parameter_elements = g.size + u.size + readout.size
    state_elements = batch * state_dim

    return FeedbackResult(
        batch=batch, input_dim=input_dim, state_dim=state_dim,
        output_dim=output_dim, spectral_norm_g=spectral_norm(g),
        iterations=iterations, max_fixed_point_residual=residual,
        max_reference_output_error=output_error,
        input_projection_macs=input_macs,
        recurrent_macs_per_iteration=recurrent_per_iteration,
        readout_macs=readout_macs, total_macs=total_macs,
        parameter_elements=parameter_elements, state_elements=state_elements,
        median_latency_ms=statistics.median(timings),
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
    if result.max_reference_output_error > 1e-4:
        raise SystemExit("FAIL: feedback fixed point differs from strict reference")


if __name__ == "__main__":
    main()

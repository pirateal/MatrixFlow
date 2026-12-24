"""4D cross-lattice projection experiment.

Tensor axes are [output_cell, input_cell, output_local, input_local].
A shared outer basis A[o_cell, r] and interaction core
K[r, input_cell, output_local, input_local] define the tensor.

Dense execution contracts the explicit 4D tensor with the input.
Factorized execution first computes a shared latent projection over
(input_cell, input_local), then fans it out over output cells.

The factorization is exact for tensors generated from A and K. It is
not an exact representation of arbitrary 4D tensors at low rank.
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class CrossLatticeResult:
    output_cells: int
    input_cells: int
    output_local: int
    input_local: int
    rank: int
    batch: int
    max_abs_error: float
    dense_macs: int
    factorized_macs: int
    arithmetic_ratio: float
    dense_elements: int
    factor_elements: int
    storage_ratio: float
    dense_median_ms: float
    factorized_median_ms: float
    measured_speedup: float


def materialize_tensor(a: np.ndarray, core: np.ndarray) -> np.ndarray:
    """Return T[oC,iC,oL,iL] = sum_r A[oC,r] K[r,iC,oL,iL]."""
    return np.einsum("or,ricd->oicd", a, core, optimize=True)


def dense_apply(tensor: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Apply an explicit 4D tensor to batch input [B,iC,iL]."""
    return np.einsum("oicd,bid->boc", tensor, x, optimize=True)


def factorized_apply(a: np.ndarray, core: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Compute core projection once per rank, then fan out over output cells."""
    latent = np.einsum("ricd,bid->brc", core, x, optimize=True)
    return np.einsum("or,brc->boc", a, latent, optimize=True)


def run_experiment(
    output_cells: int = 12,
    input_cells: int = 16,
    output_local: int = 8,
    input_local: int = 8,
    rank: int = 3,
    batch: int = 4,
    repeats: int = 15,
    seed: int = 23,
) -> CrossLatticeResult:
    dims = (output_cells, input_cells, output_local, input_local, rank, batch, repeats)
    if min(dims) <= 0:
        raise ValueError("all dimensions and repeats must be positive")
    if rank > output_cells:
        raise ValueError("rank must not exceed output_cells")

    rng = np.random.default_rng(seed)
    a = rng.standard_normal((output_cells, rank), dtype=np.float32)
    core = rng.standard_normal(
        (rank, input_cells, output_local, input_local), dtype=np.float32
    )
    x = rng.standard_normal((batch, input_cells, input_local), dtype=np.float32)
    tensor = materialize_tensor(a, core)

    expected = dense_apply(tensor, x)
    actual = factorized_apply(a, core, x)
    error = float(np.max(np.abs(expected - actual)))

    for _ in range(3):
        dense_apply(tensor, x)
        factorized_apply(a, core, x)

    dense_times: list[float] = []
    factor_times: list[float] = []
    for _ in range(repeats):
        start = time.perf_counter()
        dense_apply(tensor, x)
        dense_times.append((time.perf_counter() - start) * 1000.0)

        start = time.perf_counter()
        factorized_apply(a, core, x)
        factor_times.append((time.perf_counter() - start) * 1000.0)

    dense_macs = batch * output_cells * input_cells * output_local * input_local
    factor_macs = (
        batch * rank * input_cells * output_local * input_local
        + batch * output_cells * rank * output_local
    )
    dense_elements = output_cells * input_cells * output_local * input_local
    factor_elements = (
        output_cells * rank + rank * input_cells * output_local * input_local
    )
    dense_ms = statistics.median(dense_times)
    factor_ms = statistics.median(factor_times)

    return CrossLatticeResult(
        output_cells=output_cells,
        input_cells=input_cells,
        output_local=output_local,
        input_local=input_local,
        rank=rank,
        batch=batch,
        max_abs_error=error,
        dense_macs=dense_macs,
        factorized_macs=factor_macs,
        arithmetic_ratio=dense_macs / factor_macs,
        dense_elements=dense_elements,
        factor_elements=factor_elements,
        storage_ratio=dense_elements / factor_elements,
        dense_median_ms=dense_ms,
        factorized_median_ms=factor_ms,
        measured_speedup=dense_ms / factor_ms if factor_ms else float("inf"),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--output-cells", type=int, default=16)
    parser.add_argument("--input-cells", type=int, default=24)
    parser.add_argument("--output-local", type=int, default=12)
    parser.add_argument("--input-local", type=int, default=8)
    parser.add_argument("--rank", type=int, default=4)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=21)
    args = parser.parse_args()

    dims = (4, 5, 3, 4, 2, 2, 5) if args.smoke else (
        args.output_cells, args.input_cells, args.output_local,
        args.input_local, args.rank, args.batch, args.repeats
    )
    result = run_experiment(*dims)
    print(json.dumps(asdict(result), indent=2))
    if result.max_abs_error > 3e-4:
        raise SystemExit("FAIL: 4D dense and factorized outputs exceed tolerance")


if __name__ == "__main__":
    main()

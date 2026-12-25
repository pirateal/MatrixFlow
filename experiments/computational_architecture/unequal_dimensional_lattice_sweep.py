"""Exact FP4/GF(16) cross-lattice sweep over unequal 2D–5D axis families.

A is the shared outer basis and K the interaction core:
    T[o_outer..., o_local..., i_outer..., i_local...] = sum_r A[o_flat,r] * K[r,i_flat]
The dense and factorized execution paths use GF(16) multiplication and XOR addition.
The nonlinear variant adds an input cross-gate between an outer and a local axis,
then applies the same 4-bit S-box after projection. This tests exact contraction
reordering for the constructed structured operator, not arbitrary dense tensors.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import time
from dataclasses import asdict, dataclass

import numpy as np


SHAPES = {
    2: ((3, 2), (2, 4), (2, 3), (3, 2), 2),
    3: ((2, 3, 2), (3, 2, 2), (2, 2, 3), (2, 3, 2), 3),
    4: ((2, 3, 2, 2), (3, 2, 2, 2), (2, 2, 2, 2), (2, 3, 2, 2), 3),
    5: ((2, 2, 3, 2, 2), (3, 2, 2, 2, 2), (2, 2, 2, 2, 2), (2, 3, 2, 2, 2), 3),
}


def _gf_mul_scalar(a: int, b: int) -> int:
    out = 0
    for _ in range(4):
        if b & 1:
            out ^= a
        b >>= 1
        a <<= 1
        if a & 16:
            a ^= 0x13
    return out & 15


GF16_MUL = np.asarray(
    [[_gf_mul_scalar(a, b) for b in range(16)] for a in range(16)],
    dtype=np.uint8,
)


def _make_sbox() -> np.ndarray:
    inverse = np.zeros(16, dtype=np.uint8)
    for x in range(1, 16):
        for y in range(1, 16):
            if GF16_MUL[x, y] == 1:
                inverse[x] = y
                break
    return ((((inverse << 1) | (inverse >> 3)) ^ 9) & 15).astype(np.uint8)


GF16_SBOX = _make_sbox()


def _xor_reduce(values: np.ndarray, axis: int) -> np.ndarray:
    return np.bitwise_xor.reduce(values, axis=axis)


def materialize_tensor(basis: np.ndarray, core: np.ndarray) -> np.ndarray:
    """Construct dense T[o,i] from shared factors, using GF(16) arithmetic."""
    return _xor_reduce(GF16_MUL[basis[:, None, :], core.T[None, :, :]], axis=2)


def dense_apply(tensor: np.ndarray, x: np.ndarray) -> np.ndarray:
    products = GF16_MUL[tensor[None, :, :], x[:, None, :]]
    return _xor_reduce(products, axis=2)


def factorized_apply(basis: np.ndarray, core: np.ndarray, x: np.ndarray) -> np.ndarray:
    latent = _xor_reduce(GF16_MUL[core[None, :, :], x[:, None, :]], axis=2)
    return _xor_reduce(GF16_MUL[basis[None, :, :], latent[:, None, :]], axis=2)


def nonlinear_cross_gate(
    x: np.ndarray,
    batch: int,
    input_outer: tuple[int, ...],
    input_local: tuple[int, ...],
) -> np.ndarray:
    """Couple one outer and one local axis through a nonlinear GF(16) gate."""
    dims = (batch,) + input_outer + input_local
    shaped = x.reshape(dims)
    nonlinear = GF16_SBOX[shaped]
    outer_neighbour = np.roll(nonlinear, 1, axis=1)
    local_neighbour = np.roll(nonlinear, -1, axis=1 + len(input_outer))
    gated = np.bitwise_xor(
        nonlinear,
        GF16_MUL[outer_neighbour, local_neighbour],
    )
    return gated.reshape(batch, -1)


@dataclass(frozen=True)
class SweepRecord:
    experiment: str
    source_revision: str
    dimensions: int
    tensor_order: int
    variant: str
    output_outer_shape: tuple[int, ...]
    input_outer_shape: tuple[int, ...]
    output_local_shape: tuple[int, ...]
    input_local_shape: tuple[int, ...]
    output_elements: int
    input_elements: int
    rank: int
    batch: int
    dense_multiply_xor_ops: int
    factorized_multiply_xor_ops: int
    arithmetic_ratio: float
    dense_weight_elements: int
    factor_weight_elements: int
    storage_ratio: float
    dense_materialize_ms: float
    input_transform_ms: float
    dense_apply_ms: float
    factorized_apply_ms: float
    dense_end_to_end_ms: float
    factorized_end_to_end_ms: float
    apply_speedup: float
    measured_speedup: float
    exact_match: bool
    checksum: str


def run_case(dimensions: int, variant: str, repeats: int = 7, seed: int = 36025) -> SweepRecord:
    if dimensions not in SHAPES:
        raise ValueError("dimensions must be one of 2, 3, 4, or 5")
    if variant not in ("linear", "nonlinear_cross_gate"):
        raise ValueError("variant must be linear or nonlinear_cross_gate")
    if repeats < 1:
        raise ValueError("repeats must be positive")

    out_outer, in_outer, out_local, in_local, rank = SHAPES[dimensions]
    output_elements = int(np.prod(out_outer) * np.prod(out_local))
    input_elements = int(np.prod(in_outer) * np.prod(in_local))
    batch = 2
    rng = np.random.default_rng(seed + dimensions)
    basis = rng.integers(0, 16, size=(output_elements, rank), dtype=np.uint8)
    core = rng.integers(0, 16, size=(rank, input_elements), dtype=np.uint8)
    x = rng.integers(0, 16, size=(batch, input_elements), dtype=np.uint8)

    materialize_start = time.perf_counter()
    tensor = materialize_tensor(basis, core)
    materialize_ms = (time.perf_counter() - materialize_start) * 1000.0

    transform_times: list[float] = []
    if variant == "linear":
        transformed = x
        transform_ms = 0.0
    else:
        for _ in range(repeats):
            start = time.perf_counter()
            nonlinear_cross_gate(x, batch, in_outer, in_local)
            transform_times.append((time.perf_counter() - start) * 1000.0)
        transform_ms = statistics.median(transform_times)
        transformed = nonlinear_cross_gate(x, batch, in_outer, in_local)

    dense = dense_apply(tensor, transformed)
    factored = factorized_apply(basis, core, transformed)
    if variant == "nonlinear_cross_gate":
        dense = GF16_SBOX[dense]
        factored = GF16_SBOX[factored]
    exact = bool(np.array_equal(dense, factored))
    if not exact:
        raise AssertionError("dense and factorized GF(16) paths differ")

    dense_times: list[float] = []
    factor_times: list[float] = []
    for _ in range(repeats):
        start = time.perf_counter()
        dense_now = dense_apply(tensor, transformed)
        if variant == "nonlinear_cross_gate":
            dense_now = GF16_SBOX[dense_now]
        dense_times.append((time.perf_counter() - start) * 1000.0)

        start = time.perf_counter()
        factor_now = factorized_apply(basis, core, transformed)
        if variant == "nonlinear_cross_gate":
            factor_now = GF16_SBOX[factor_now]
        factor_times.append((time.perf_counter() - start) * 1000.0)

        if not np.array_equal(dense_now, factor_now):
            raise AssertionError("timed dense/factorized result mismatch")

    dense_ms = statistics.median(dense_times)
    factor_ms = statistics.median(factor_times)
    dense_ops = batch * output_elements * input_elements
    factor_ops = batch * rank * (input_elements + output_elements)
    dense_weights = output_elements * input_elements
    factor_weights = rank * (output_elements + input_elements)
    checksum = hashlib.sha256(dense.tobytes()).hexdigest()
    return SweepRecord(
        experiment="unequal_dimensional_fp4_cross_lattice",
        source_revision=os.environ.get("GITHUB_SHA", "local"),
        dimensions=dimensions,
        tensor_order=4 * dimensions,
        variant=variant,
        output_outer_shape=out_outer,
        input_outer_shape=in_outer,
        output_local_shape=out_local,
        input_local_shape=in_local,
        output_elements=output_elements,
        input_elements=input_elements,
        rank=rank,
        batch=batch,
        dense_multiply_xor_ops=dense_ops,
        factorized_multiply_xor_ops=factor_ops,
        arithmetic_ratio=dense_ops / factor_ops,
        dense_weight_elements=dense_weights,
        factor_weight_elements=factor_weights,
        storage_ratio=dense_weights / factor_weights,
        dense_materialize_ms=materialize_ms,
        input_transform_ms=transform_ms,
        dense_apply_ms=dense_ms,
        factorized_apply_ms=factor_ms,
        dense_end_to_end_ms=transform_ms + dense_ms,
        factorized_end_to_end_ms=transform_ms + factor_ms,
        apply_speedup=dense_ms / factor_ms if factor_ms else float("inf"),
        measured_speedup=(transform_ms + dense_ms) / (transform_ms + factor_ms) if (transform_ms + factor_ms) else float("inf"),
        exact_match=exact,
        checksum=checksum,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dimension", type=int, choices=(2, 3, 4, 5), required=True)
    parser.add_argument("--repeats", type=int, default=7)
    args = parser.parse_args()
    for variant in ("linear", "nonlinear_cross_gate"):
        print(json.dumps(asdict(run_case(args.dimension, variant, args.repeats))))


if __name__ == "__main__":
    main()

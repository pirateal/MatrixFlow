"""Pass40: GF(16) low-rank operators with exact sparse INT4 residual correction.

A is an output basis, K is an interaction core, and E is a sparse GF(16)
residual. The represented weight matrix is W = A*K XOR E. Each residual value
is one 4-bit nibble; row/column coordinates are charged in the storage model.
This evaluates a structured-plus-sparse family, not arbitrary model weights.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import statistics
import time
from dataclasses import asdict, dataclass

import numpy as np

from unequal_dimensional_lattice_sweep import GF16_MUL, SHAPES, dense_apply, factorized_apply, materialize_tensor


def _index_bits(size: int) -> int:
    return max(1, (size - 1).bit_length())


def apply_factorized_with_residual(
    basis: np.ndarray,
    core: np.ndarray,
    inputs: np.ndarray,
    residual_rows: np.ndarray,
    residual_cols: np.ndarray,
    residual_values: np.ndarray,
) -> np.ndarray:
    output = factorized_apply(basis, core, inputs)
    if residual_values.size:
        for batch_index in range(inputs.shape[0]):
            products = GF16_MUL[residual_values, inputs[batch_index, residual_cols]]
            np.bitwise_xor.at(output[batch_index], residual_rows, products)
    return output


@dataclass(frozen=True)
class ResidualSweepRecord:
    experiment: str
    source_revision: str
    dimensions: int
    tensor_order: int
    output_elements: int
    input_elements: int
    rank: int
    residual_density_requested: float
    residual_nonzeros: int
    actual_residual_density: float
    residual_value_bits: int
    residual_row_index_bits: int
    residual_column_index_bits: int
    dense_storage_bits: int
    factor_storage_bits: int
    residual_storage_bits: int
    total_factor_plus_residual_storage_bits: int
    storage_ratio: float
    dense_multiply_xor_ops: int
    factor_plus_residual_multiply_xor_ops: int
    arithmetic_ratio: float
    batch: int
    materialize_base_ms: float
    dense_apply_ms: float
    factorized_residual_apply_ms: float
    measured_speedup: float
    exact_weight_reconstruction: bool
    exact_output_match: bool
    residual_coordinates_included: bool
    factor_creation_included_in_apply: bool
    checksum: str


def run_case(
    dimensions: int,
    rank: int,
    residual_density: float,
    repeats: int = 7,
    seed: int = 40040,
) -> ResidualSweepRecord:
    if dimensions not in SHAPES:
        raise ValueError("dimensions must be one of 2, 3, 4, or 5")
    if residual_density < 0.0 or residual_density > 0.25:
        raise ValueError("residual_density must be between 0 and 0.25")
    if repeats < 1:
        raise ValueError("repeats must be positive")

    out_outer, in_outer, out_local, in_local, _ = SHAPES[dimensions]
    output_elements = int(np.prod(out_outer) * np.prod(out_local))
    input_elements = int(np.prod(in_outer) * np.prod(in_local))
    if rank < 1 or rank > min(output_elements, input_elements):
        raise ValueError("rank must be between 1 and min(output_elements, input_elements)")

    rng = np.random.default_rng(
        seed + dimensions * 1009 + rank * 37 + int(round(residual_density * 10000))
    )
    basis = rng.integers(0, 16, size=(output_elements, rank), dtype=np.uint8)
    core = rng.integers(0, 16, size=(rank, input_elements), dtype=np.uint8)
    batch = 2
    inputs = rng.integers(0, 16, size=(batch, input_elements), dtype=np.uint8)

    materialize_start = time.perf_counter()
    base_weights = materialize_tensor(basis, core)
    materialize_base_ms = (time.perf_counter() - materialize_start) * 1000.0

    total_weights = output_elements * input_elements
    residual_nonzeros = int(round(total_weights * residual_density))
    if residual_nonzeros:
        flat_positions = rng.choice(total_weights, size=residual_nonzeros, replace=False)
        residual_rows = (flat_positions // input_elements).astype(np.int32)
        residual_cols = (flat_positions % input_elements).astype(np.int32)
        residual_values = rng.integers(1, 16, size=residual_nonzeros, dtype=np.uint8)
    else:
        residual_rows = np.empty(0, dtype=np.int32)
        residual_cols = np.empty(0, dtype=np.int32)
        residual_values = np.empty(0, dtype=np.uint8)

    dense_weights = base_weights.copy()
    if residual_nonzeros:
        np.bitwise_xor.at(dense_weights, (residual_rows, residual_cols), residual_values)

    reconstructed = materialize_tensor(basis, core)
    if residual_nonzeros:
        np.bitwise_xor.at(reconstructed, (residual_rows, residual_cols), residual_values)
    exact_weights = bool(np.array_equal(dense_weights, reconstructed))
    if not exact_weights:
        raise AssertionError("factor + sparse INT4 residual failed exact weight reconstruction")

    dense_output = dense_apply(dense_weights, inputs)
    factored_output = apply_factorized_with_residual(
        basis, core, inputs, residual_rows, residual_cols, residual_values
    )
    exact_output = bool(np.array_equal(dense_output, factored_output))
    if not exact_output:
        raise AssertionError("dense and factor + residual outputs differ")

    dense_times: list[float] = []
    factor_times: list[float] = []
    for _ in range(repeats):
        start = time.perf_counter()
        dense_now = dense_apply(dense_weights, inputs)
        dense_times.append((time.perf_counter() - start) * 1000.0)

        start = time.perf_counter()
        factor_now = apply_factorized_with_residual(
            basis, core, inputs, residual_rows, residual_cols, residual_values
        )
        factor_times.append((time.perf_counter() - start) * 1000.0)
        if not np.array_equal(dense_now, factor_now):
            raise AssertionError("timed factor + residual result mismatch")

    dense_apply_ms = statistics.median(dense_times)
    factorized_residual_apply_ms = statistics.median(factor_times)
    batch_dense_ops = batch * output_elements * input_elements
    batch_factored_ops = batch * (
        rank * (output_elements + input_elements) + residual_nonzeros
    )

    value_bits = 4
    row_bits = _index_bits(output_elements)
    column_bits = _index_bits(input_elements)
    dense_storage_bits = value_bits * total_weights
    factor_storage_bits = value_bits * (basis.size + core.size)
    residual_storage_bits = residual_nonzeros * (value_bits + row_bits + column_bits)
    total_storage_bits = factor_storage_bits + residual_storage_bits
    checksum = hashlib.sha256(dense_output.tobytes()).hexdigest()

    return ResidualSweepRecord(
        experiment="pass40_gf16_rank_sparse_int4_residual",
        source_revision=os.environ.get("GITHUB_SHA", "local"),
        dimensions=dimensions,
        tensor_order=4 * dimensions,
        output_elements=output_elements,
        input_elements=input_elements,
        rank=rank,
        residual_density_requested=residual_density,
        residual_nonzeros=residual_nonzeros,
        actual_residual_density=residual_nonzeros / total_weights,
        residual_value_bits=value_bits,
        residual_row_index_bits=row_bits,
        residual_column_index_bits=column_bits,
        dense_storage_bits=dense_storage_bits,
        factor_storage_bits=factor_storage_bits,
        residual_storage_bits=residual_storage_bits,
        total_factor_plus_residual_storage_bits=total_storage_bits,
        storage_ratio=dense_storage_bits / total_storage_bits,
        dense_multiply_xor_ops=batch_dense_ops,
        factor_plus_residual_multiply_xor_ops=batch_factored_ops,
        arithmetic_ratio=batch_dense_ops / batch_factored_ops,
        batch=batch,
        materialize_base_ms=materialize_base_ms,
        dense_apply_ms=dense_apply_ms,
        factorized_residual_apply_ms=factorized_residual_apply_ms,
        measured_speedup=dense_apply_ms / factorized_residual_apply_ms,
        exact_weight_reconstruction=exact_weights,
        exact_output_match=exact_output,
        residual_coordinates_included=True,
        factor_creation_included_in_apply=False,
        checksum=checksum,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dimension", type=int, choices=(2, 3, 4, 5), required=True)
    parser.add_argument("--rank", type=int, required=True)
    parser.add_argument("--residual-density", type=float, default=0.01)
    parser.add_argument("--repeats", type=int, default=7)
    args = parser.parse_args()
    record = run_case(
        args.dimension, args.rank, args.residual_density, repeats=args.repeats
    )
    print(json.dumps(asdict(record), sort_keys=True))


if __name__ == "__main__":
    main()

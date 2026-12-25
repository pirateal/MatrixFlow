"""Pass41: real model weight approximation with FP16 factors + sparse INT4 residuals.

This is numerical approximation, not GF(16) field arithmetic. Source weights
are BF16, low-rank factors are FP16, and sparse residual values are signed
4-bit integers with an explicit scale. Row/column index costs are included.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from hf_activation_io import load_projection_activations


def _index_bits(size: int) -> int:
    return max(1, (size - 1).bit_length())


def randomized_factor(weight: np.ndarray, rank: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    m, n = weight.shape
    if rank < 1 or rank > min(m, n):
        raise ValueError(f"rank must be in [1, {min(m, n)}]")
    width = min(min(m, n), rank + 12)
    rng = np.random.default_rng(seed)
    omega = rng.standard_normal((n, width), dtype=np.float32)
    y = weight @ omega
    q, _ = np.linalg.qr(y, mode="reduced")
    for _ in range(2):
        z = weight.T @ q
        z, _ = np.linalg.qr(z, mode="reduced")
        y = weight @ z
        q, _ = np.linalg.qr(y, mode="reduced")
    small = q.T @ weight
    u_small, singular_values, vt = np.linalg.svd(small, full_matrices=False)
    left = (q @ u_small[:, :rank]) * singular_values[:rank]
    right = vt[:rank, :]
    return left.astype(np.float16), right.astype(np.float16)


@dataclass(frozen=True)
class WeightApproximationRecord:
    experiment: str
    model_id: str
    model_revision: str
    model_file_sha256: str
    layer_index: int
    projection: str
    source_shape: tuple[int, int]
    rank: int
    residual_density_requested: float
    residual_nonzeros: int
    actual_residual_density: float
    factor_dtype: str
    residual_dtype: str
    residual_scale: float
    dense_storage_bits: int
    factor_storage_bits: int
    residual_storage_bits: int
    residual_index_bits: int
    total_factor_residual_storage_bits: int
    storage_ratio: float
    dense_multiply_add_ops: int
    factor_residual_multiply_add_ops: int
    operation_ratio: float
    batch_size: int
    input_distribution: str
    activation_rows: int
    activation_data_sha256: str
    factor_build_ms: float
    residual_extract_ms: float
    dense_apply_ms: float
    factor_residual_apply_ms: float
    apply_speedup: float
    weight_relative_fro_error: float
    weight_max_abs_error: float
    output_relative_error: float
    output_cosine_similarity: float
    output_max_abs_error: float
    output_error_target: float
    meets_output_error_target: bool
    factor_creation_in_apply: bool
    residual_coordinates_included: bool
    residual_scale_included: bool
    checksum: str


def run_case(
    weight: np.ndarray,
    model_id: str,
    model_revision: str,
    model_file_sha256: str,
    layer_index: int,
    projection: str,
    rank: int,
    residual_density: float,
    repeats: int = 5,
    batch_size: int = 32,
    output_error_target: float = 0.01,
    seed: int = 41041,
    activation_inputs: np.ndarray | None = None,
    activation_data_sha256: str = "",
) -> WeightApproximationRecord:
    w = np.asarray(weight, dtype=np.float32)
    if w.ndim != 2 or not np.isfinite(w).all():
        raise ValueError("weight must be a finite 2D matrix")
    m, n = w.shape
    if rank < 1 or rank > min(m, n):
        raise ValueError(f"rank must be in [1, {min(m, n)}]")
    if not 0.0 <= residual_density <= 0.10:
        raise ValueError("residual_density must be between 0 and 0.10")
    if repeats < 1 or batch_size < 1 or output_error_target <= 0:
        raise ValueError("repeats, batch_size and output_error_target must be positive")

    start = time.perf_counter()
    left16, right16 = randomized_factor(w, rank, seed + rank)
    left = left16.astype(np.float32)
    right = right16.astype(np.float32)
    base = left @ right
    factor_build_ms = (time.perf_counter() - start) * 1000.0

    residual_start = time.perf_counter()
    error = w - base
    total = m * n
    residual_count = int(round(total * residual_density))
    if residual_count:
        flat_abs = np.abs(error).reshape(-1)
        positions = np.argpartition(flat_abs, total - residual_count)[-residual_count:]
        rows = (positions // n).astype(np.int32)
        cols = (positions % n).astype(np.int32)
        values = error.reshape(-1)[positions]
        scale = float(np.max(np.abs(values)) / 7.0)
        if not math.isfinite(scale) or scale <= 0.0:
            scale = 1.0
        residual_q = np.clip(np.rint(values / scale), -8, 7).astype(np.int8)
    else:
        rows = np.empty(0, dtype=np.int32)
        cols = np.empty(0, dtype=np.int32)
        residual_q = np.empty(0, dtype=np.int8)
        scale = 0.0
    residual_extract_ms = (time.perf_counter() - residual_start) * 1000.0

    reconstructed = base.copy()
    if residual_count:
        reconstructed[rows, cols] += residual_q.astype(np.float32) * scale

    weight_norm = float(np.linalg.norm(w))
    weight_error = reconstructed - w
    weight_relative_error = float(np.linalg.norm(weight_error) / max(weight_norm, 1e-30))
    weight_max_abs_error = float(np.max(np.abs(weight_error)))

    if activation_inputs is None:
        rng = np.random.default_rng(seed + 9001)
        inputs = rng.standard_normal((batch_size, n), dtype=np.float32)
        input_distribution = "gaussian_reference"
        activation_rows = 0
        activation_hash = ""
    else:
        inputs = np.asarray(activation_inputs, dtype=np.float32)
        if inputs.ndim != 2 or inputs.shape[0] < 1 or inputs.shape[1] != n:
            raise ValueError(f"activation inputs must have shape [rows, {n}]")
        if not np.isfinite(inputs).all() or len(activation_data_sha256) != 64:
            raise ValueError("invalid activation values or missing SHA256 digest")
        input_distribution = "smollm2_layer15_forward_activation"
        activation_rows = int(inputs.shape[0])
        activation_hash = activation_data_sha256
    timed_inputs = inputs[: min(batch_size, inputs.shape[0])]
    dense_output = inputs @ w.T

    def factor_apply(x: np.ndarray) -> np.ndarray:
        output = (x @ right.T) @ left.T
        if residual_count:
            residual_values = residual_q.astype(np.float32) * scale
            for batch in range(x.shape[0]):
                np.add.at(output[batch], rows, x[batch, cols] * residual_values)
        return output

    factor_output = factor_apply(inputs)
    output_delta = factor_output - dense_output
    output_relative_error = float(
        np.linalg.norm(output_delta) / max(float(np.linalg.norm(dense_output)), 1e-30)
    )
    denom = float(np.linalg.norm(factor_output) * np.linalg.norm(dense_output))
    output_cosine = float(np.sum(factor_output * dense_output) / max(denom, 1e-30))
    output_max_abs_error = float(np.max(np.abs(output_delta)))

    dense_times: list[float] = []
    factor_times: list[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        dense_now = timed_inputs @ w.T
        dense_times.append((time.perf_counter() - t0) * 1000.0)
        t0 = time.perf_counter()
        factor_now = factor_apply(timed_inputs)
        factor_times.append((time.perf_counter() - t0) * 1000.0)
        if not np.isfinite(dense_now).all() or not np.isfinite(factor_now).all():
            raise FloatingPointError("Non-finite output in benchmark")

    dense_apply_ms = statistics.median(dense_times)
    factor_apply_ms = statistics.median(factor_times)
    row_bits, col_bits = _index_bits(m), _index_bits(n)
    dense_storage = total * 16
    factor_storage = (m * rank + rank * n) * 16
    index_storage = residual_count * (row_bits + col_bits)
    residual_storage = residual_count * 4 + index_storage + (32 if residual_count else 0)
    total_storage = factor_storage + residual_storage
    timed_batch_size = int(timed_inputs.shape[0])
    dense_ops = 2 * timed_batch_size * total
    factor_ops = 2 * timed_batch_size * (rank * (m + n) + residual_count)
    digest = hashlib.sha256(dense_output.tobytes()).hexdigest()

    return WeightApproximationRecord(
        experiment="pass41_hf_weight_fp16_factor_int4_residual",
        model_id=model_id,
        model_revision=model_revision,
        model_file_sha256=model_file_sha256,
        layer_index=int(layer_index),
        projection=projection,
        source_shape=(m, n),
        rank=int(rank),
        residual_density_requested=float(residual_density),
        residual_nonzeros=residual_count,
        actual_residual_density=residual_count / total,
        factor_dtype="float16",
        residual_dtype="signed_int4",
        residual_scale=scale,
        dense_storage_bits=dense_storage,
        factor_storage_bits=factor_storage,
        residual_storage_bits=residual_storage,
        residual_index_bits=index_storage,
        total_factor_residual_storage_bits=total_storage,
        storage_ratio=dense_storage / total_storage,
        dense_multiply_add_ops=dense_ops,
        factor_residual_multiply_add_ops=factor_ops,
        operation_ratio=dense_ops / factor_ops,
        batch_size=timed_batch_size,
        input_distribution=input_distribution,
        activation_rows=activation_rows,
        activation_data_sha256=activation_hash,
        factor_build_ms=factor_build_ms,
        residual_extract_ms=residual_extract_ms,
        dense_apply_ms=dense_apply_ms,
        factor_residual_apply_ms=factor_apply_ms,
        apply_speedup=dense_apply_ms / max(factor_apply_ms, 1e-30),
        weight_relative_fro_error=weight_relative_error,
        weight_max_abs_error=weight_max_abs_error,
        output_relative_error=output_relative_error,
        output_cosine_similarity=output_cosine,
        output_max_abs_error=output_max_abs_error,
        output_error_target=float(output_error_target),
        meets_output_error_target=output_relative_error <= output_error_target,
        factor_creation_in_apply=False,
        residual_coordinates_included=True,
        residual_scale_included=True,
        checksum=digest,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-dir", type=Path, default=Path("model-sample"))
    parser.add_argument("--projection", choices=("gate_proj", "up_proj", "down_proj"), required=True)
    parser.add_argument("--rank", type=int, required=True)
    parser.add_argument("--residual-density", type=float, required=True)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--activation-dir", type=Path, default=None)
    args = parser.parse_args()
    manifest = json.loads((args.sample_dir / "manifest.json").read_text(encoding="utf-8"))
    with np.load(args.sample_dir / "smollm2_mlp_layer15.npz") as data:
        weight = np.asarray(data[args.projection], dtype=np.float32)
    activation_inputs = None
    activation_sha256 = ""
    if args.activation_dir is not None:
        activation_inputs, activation_manifest = load_projection_activations(
            args.activation_dir, args.projection, weight.shape[1],
            expected_model_revision=manifest["model_revision"],
            expected_model_file_sha256=manifest["model_file_sha256"],
        )
        activation_sha256 = activation_manifest["activation_file_sha256"]
    record = run_case(
        weight=weight,
        model_id=manifest["model_id"],
        model_revision=manifest["model_revision"],
        model_file_sha256=manifest["model_file_sha256"],
        layer_index=manifest["layer_index"],
        projection=args.projection,
        rank=args.rank,
        residual_density=args.residual_density,
        repeats=args.repeats,
        activation_inputs=activation_inputs,
        activation_data_sha256=activation_sha256,
    )
    print(json.dumps(asdict(record), sort_keys=True))


if __name__ == "__main__":
    main()

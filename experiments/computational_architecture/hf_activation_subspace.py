"""Pass46 activation-conditioned subspace projection on real SmolLM2 weights.

Learn a right-hand input subspace from training-prompt activations only:
    Q = V[:, :rank]
    B = W @ Q
    y ~= (x @ Q) @ B.T

Both factors are stored and measured after FP16 round-trip. Output error is
reported on train prompts and disjoint holdout prompts; candidate selection
uses holdout error only. This is lossy approximation, not lossless compression.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from hf_activation_io import load_projection_activation_split


EXPERIMENT = "pass46_smollm2_activation_conditioned_input_subspace"


def activation_basis(train_inputs: np.ndarray, rank: int) -> np.ndarray:
    """Return the top-rank right singular vectors of training activations."""
    x = np.asarray(train_inputs, dtype=np.float32)
    if x.ndim != 2 or min(x.shape) < 1 or not np.isfinite(x).all():
        raise ValueError("training activations must be a non-empty finite 2D array")
    maximum_rank = min(x.shape)
    if rank < 1 or rank > maximum_rank:
        raise ValueError(f"rank must be in [1, {maximum_rank}] for train shape {x.shape}")
    _, _, vh = np.linalg.svd(x, full_matrices=False)
    return vh[:rank].T.astype(np.float32, copy=True)


def apply_subspace(inputs: np.ndarray, q: np.ndarray, factors: np.ndarray) -> np.ndarray:
    """Apply the compressed projection, with factors shaped output x rank."""
    return (inputs @ q) @ factors.T


def _relative_error(approx: np.ndarray, reference: np.ndarray) -> float:
    return float(
        np.linalg.norm(approx - reference)
        / max(float(np.linalg.norm(reference)), 1e-30)
    )


def _cosine_similarity(approx: np.ndarray, reference: np.ndarray) -> float:
    denom = float(np.linalg.norm(approx) * np.linalg.norm(reference))
    return float(np.sum(approx * reference) / max(denom, 1e-30))


def _array_sha256(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


@dataclass(frozen=True)
class ActivationSubspaceRecord:
    experiment: str
    model_id: str
    model_revision: str
    model_file_sha256: str
    layer_index: int
    projection: str
    source_shape: tuple[int, int]
    rank: int
    residual_density_requested: float
    residual_extract_ms: float
    train_prompt_count: int
    holdout_prompt_count: int
    train_prompt_indices: tuple[int, ...]
    holdout_prompt_indices: tuple[int, ...]
    train_activation_rows: int
    holdout_activation_rows: int
    activation_rows: int
    activation_data_sha256: str
    input_distribution: str
    factor_dtype: str
    dense_storage_bits: int
    factor_storage_bits: int
    storage_ratio: float
    dense_multiply_add_ops: int
    factor_multiply_add_ops: int
    operation_ratio: float
    timed_batch_size: int
    factor_build_ms: float
    dense_apply_ms: float
    subspace_apply_ms: float
    apply_speedup: float
    train_output_relative_error: float
    holdout_output_relative_error: float
    output_relative_error: float
    output_cosine_similarity: float
    output_max_abs_error: float
    weight_relative_fro_error: float
    output_error_target: float
    meets_holdout_error_target: bool
    checksum_dense_holdout: str
    checksum_subspace_holdout: str


def run_case(
    weight: np.ndarray,
    train_inputs: np.ndarray,
    holdout_inputs: np.ndarray,
    *,
    model_id: str,
    model_revision: str,
    model_file_sha256: str,
    layer_index: int,
    projection: str,
    activation_data_sha256: str,
    train_prompt_indices: tuple[int, ...],
    holdout_prompt_indices: tuple[int, ...],
    train_prompt_count: int,
    holdout_prompt_count: int,
    rank: int,
    repeats: int = 7,
    batch_size: int = 32,
    output_error_target: float = 0.01,
) -> ActivationSubspaceRecord:
    w = np.asarray(weight, dtype=np.float32)
    x_train = np.asarray(train_inputs, dtype=np.float32)
    x_holdout = np.asarray(holdout_inputs, dtype=np.float32)
    if w.ndim != 2 or min(w.shape) < 1 or not np.isfinite(w).all():
        raise ValueError("weight must be a non-empty finite 2D array")
    for label, value in (("training", x_train), ("holdout", x_holdout)):
        if value.ndim != 2 or value.shape[0] < 1 or value.shape[1] != w.shape[1]:
            raise ValueError(f"{label} activation shape is incompatible with weight input width")
        if not np.isfinite(value).all():
            raise ValueError(f"{label} activations contain non-finite values")
    if len(activation_data_sha256) != 64:
        raise ValueError("activation archive SHA256 digest is required")
    if repeats < 1 or batch_size < 1 or output_error_target <= 0:
        raise ValueError("repeats, batch size and output error target must be positive")
    if not train_prompt_indices or not holdout_prompt_indices:
        raise ValueError("train and holdout prompt-index lists must be non-empty")
    if set(train_prompt_indices) & set(holdout_prompt_indices):
        raise ValueError("training and holdout prompt indices must be disjoint")

    build_start = time.perf_counter()
    q = activation_basis(x_train, rank)
    # Measure the representation that is actually stored, not FP32 factors.
    q = q.astype(np.float16).astype(np.float32)
    factors = (w @ q).astype(np.float16).astype(np.float32)
    factor_build_ms = (time.perf_counter() - build_start) * 1000.0

    train_dense = x_train @ w.T
    train_approx = apply_subspace(x_train, q, factors)
    holdout_dense = x_holdout @ w.T
    holdout_approx = apply_subspace(x_holdout, q, factors)

    train_error = _relative_error(train_approx, train_dense)
    holdout_error = _relative_error(holdout_approx, holdout_dense)
    holdout_cosine = _cosine_similarity(holdout_approx, holdout_dense)
    holdout_max_abs = float(np.max(np.abs(holdout_approx - holdout_dense)))
    weight_approx = factors @ q.T
    weight_error = _relative_error(weight_approx, w)

    output_count, input_count = w.shape
    dense_storage_bits = int(w.size * 16)  # source checkpoint values are BF16
    factor_storage_bits = int((q.size + factors.size) * 16)
    storage_ratio = dense_storage_bits / max(factor_storage_bits, 1)
    dense_ops_per_row = 2 * output_count * input_count
    factor_ops_per_row = 2 * rank * (input_count + output_count)
    operation_ratio = dense_ops_per_row / max(factor_ops_per_row, 1)

    timed_inputs = x_holdout[: min(batch_size, x_holdout.shape[0])]
    # Warm both paths before taking the median.
    _ = timed_inputs @ w.T
    _ = apply_subspace(timed_inputs, q, factors)
    dense_times: list[float] = []
    subspace_times: list[float] = []
    for _ in range(repeats):
        start = time.perf_counter()
        dense_now = timed_inputs @ w.T
        dense_times.append((time.perf_counter() - start) * 1000.0)
        start = time.perf_counter()
        subspace_now = apply_subspace(timed_inputs, q, factors)
        subspace_times.append((time.perf_counter() - start) * 1000.0)
        if not np.isfinite(dense_now).all() or not np.isfinite(subspace_now).all():
            raise FloatingPointError("non-finite output during timed application")

    dense_apply_ms = statistics.median(dense_times)
    subspace_apply_ms = statistics.median(subspace_times)
    timed_batch_size = int(timed_inputs.shape[0])
    return ActivationSubspaceRecord(
        experiment=EXPERIMENT,
        model_id=model_id,
        model_revision=model_revision,
        model_file_sha256=model_file_sha256,
        layer_index=int(layer_index),
        projection=projection,
        source_shape=(output_count, input_count),
        rank=int(rank),
        residual_density_requested=0.0,
        residual_extract_ms=0.0,
        train_prompt_count=int(train_prompt_count),
        holdout_prompt_count=int(holdout_prompt_count),
        train_prompt_indices=tuple(int(i) for i in train_prompt_indices),
        holdout_prompt_indices=tuple(int(i) for i in holdout_prompt_indices),
        train_activation_rows=int(x_train.shape[0]),
        holdout_activation_rows=int(x_holdout.shape[0]),
        activation_rows=int(x_train.shape[0] + x_holdout.shape[0]),
        activation_data_sha256=activation_data_sha256,
        input_distribution="smollm2_layer15_forward_activation",
        factor_dtype="float16",
        dense_storage_bits=dense_storage_bits,
        factor_storage_bits=factor_storage_bits,
        storage_ratio=storage_ratio,
        dense_multiply_add_ops=int(timed_batch_size * dense_ops_per_row),
        factor_multiply_add_ops=int(timed_batch_size * factor_ops_per_row),
        operation_ratio=operation_ratio,
        timed_batch_size=timed_batch_size,
        factor_build_ms=factor_build_ms,
        dense_apply_ms=dense_apply_ms,
        subspace_apply_ms=subspace_apply_ms,
        apply_speedup=dense_apply_ms / max(subspace_apply_ms, 1e-30),
        train_output_relative_error=train_error,
        holdout_output_relative_error=holdout_error,
        output_relative_error=holdout_error,  # candidate gate always uses disjoint holdout
        output_cosine_similarity=holdout_cosine,
        output_max_abs_error=holdout_max_abs,
        weight_relative_fro_error=weight_error,
        output_error_target=float(output_error_target),
        meets_holdout_error_target=holdout_error <= output_error_target,
        checksum_dense_holdout=_array_sha256(holdout_dense),
        checksum_subspace_holdout=_array_sha256(holdout_approx),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-dir", type=Path, default=Path("model-sample"))
    parser.add_argument("--activation-dir", type=Path, default=Path("activation-data"))
    parser.add_argument("--projection", choices=("gate_proj", "up_proj", "down_proj"), required=True)
    parser.add_argument("--rank", type=int, required=True)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    manifest = json.loads((args.sample_dir / "manifest.json").read_text(encoding="utf-8"))
    with np.load(args.sample_dir / "smollm2_mlp_layer15.npz") as data:
        weight = np.asarray(data[args.projection], dtype=np.float32)
    train, holdout, activation_manifest = load_projection_activation_split(
        args.activation_dir,
        args.projection,
        weight.shape[1],
        expected_model_revision=manifest["model_revision"],
        expected_model_file_sha256=manifest["model_file_sha256"],
    )
    prompt_split = activation_manifest["prompt_split"]
    record = run_case(
        weight,
        train,
        holdout,
        model_id=manifest["model_id"],
        model_revision=manifest["model_revision"],
        model_file_sha256=manifest["model_file_sha256"],
        layer_index=manifest["layer_index"],
        projection=args.projection,
        activation_data_sha256=activation_manifest["activation_file_sha256"],
        train_prompt_indices=tuple(prompt_split["train_prompt_indices"]),
        holdout_prompt_indices=tuple(prompt_split["holdout_prompt_indices"]),
        train_prompt_count=int(prompt_split["train_prompt_count"]),
        holdout_prompt_count=int(prompt_split["holdout_prompt_count"]),
        rank=args.rank,
        repeats=args.repeats,
        batch_size=args.batch_size,
    )
    print(json.dumps(asdict(record), sort_keys=True))


if __name__ == "__main__":
    main()

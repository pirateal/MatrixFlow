"""Pass48 output-tiled activation-weighted SVD for real SmolLM2 projections.

Each output tile learns its own input-to-latent factors from the tile's
training projection outputs. This avoids forcing all output channels through a
single global subspace:

    Y_g = X_train @ W_g.T
    Y_g ~= U_g,k @ S_g,k @ V_g,k.T
    A_g = argmin ||X_train @ A_g - U_g,k @ S_g,k||_F
    y_g ~= (x @ A_g) @ V_g,k.T

The tile factors are FP16-round-tripped before evaluation. Accuracy is
measured on disjoint holdout prompts. The representation is lossy and is only
eligible if holdout error, serialized factor storage and measured application
speed all beat their strict gates.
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


EXPERIMENT = "pass48_smollm2_output_block_weighted_svd"


def _relative_error(approx: np.ndarray, reference: np.ndarray) -> float:
    return float(
        np.linalg.norm(approx - reference)
        / max(float(np.linalg.norm(reference)), 1e-30)
    )


def _cosine_similarity(approx: np.ndarray, reference: np.ndarray) -> float:
    denominator = float(np.linalg.norm(approx) * np.linalg.norm(reference))
    return float(np.sum(approx * reference) / max(denominator, 1e-30))


def _array_sha256(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def fit_output_block_factors(
    weight: np.ndarray,
    train_inputs: np.ndarray,
    output_block_size: int,
    rank: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit independent input/output factors for each output-channel tile.

    Returns input_factors [groups, input_features, rank] and zero-padded
    output_factors [groups, output_block_size, rank]. The final partial tile is
    padded in the runtime buffer; storage and operation accounting charge the
    full padded tile width so the estimates match the executed representation.
    """
    w = np.asarray(weight, dtype=np.float32)
    x = np.asarray(train_inputs, dtype=np.float32)
    if w.ndim != 2 or min(w.shape) < 1 or not np.isfinite(w).all():
        raise ValueError("weight must be a non-empty finite 2D matrix")
    if x.ndim != 2 or x.shape[0] < 1 or x.shape[1] != w.shape[1]:
        raise ValueError("training activations have incompatible shape")
    if not np.isfinite(x).all():
        raise ValueError("training activations contain non-finite values")
    if output_block_size < 1:
        raise ValueError("output block size must be positive")

    outputs, inputs = w.shape
    groups = (outputs + output_block_size - 1) // output_block_size
    if rank < 1 or rank > min(x.shape[0], output_block_size):
        raise ValueError(
            f"rank must be in [1, {min(x.shape[0], output_block_size)}]"
        )

    a_blocks = np.empty((groups, inputs, rank), dtype=np.float32)
    b_blocks = np.zeros((groups, output_block_size, rank), dtype=np.float32)
    for group in range(groups):
        start = group * output_block_size
        stop = min(start + output_block_size, outputs)
        tile_weight = w[start:stop]
        tile_output = x @ tile_weight.T
        left, singular, right_t = np.linalg.svd(tile_output, full_matrices=False)
        if rank > len(singular):
            raise ValueError(
                f"rank {rank} exceeds final output tile width {len(singular)}"
            )
        target = left[:, :rank] * singular[:rank]
        a_blocks[group] = np.linalg.lstsq(x, target, rcond=1e-6)[0]
        b_blocks[group, : stop - start] = right_t[:rank].T
    return a_blocks, b_blocks


def apply_output_block_factors(
    inputs: np.ndarray,
    input_factors: np.ndarray,
    output_factors: np.ndarray,
    output_count: int,
) -> np.ndarray:
    latent = np.einsum("bn,gnk->bgk", inputs, input_factors, optimize=True)
    blocks = np.einsum("bgk,gok->bgo", latent, output_factors, optimize=True)
    return blocks.reshape(inputs.shape[0], -1)[:, :output_count]


@dataclass(frozen=True)
class OutputBlockSVDRecord:
    experiment: str
    model_id: str
    model_revision: str
    model_file_sha256: str
    layer_index: int
    projection: str
    source_shape: tuple[int, int]
    output_block_size: int
    output_block_count: int
    rank: int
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
    output_block_apply_ms: float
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
    checksum_output_block_holdout: str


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
    output_block_size: int,
    rank: int,
    repeats: int = 7,
    batch_size: int = 32,
    output_error_target: float = 0.01,
) -> OutputBlockSVDRecord:
    w = np.asarray(weight, dtype=np.float32)
    x_train = np.asarray(train_inputs, dtype=np.float32)
    x_holdout = np.asarray(holdout_inputs, dtype=np.float32)
    if w.ndim != 2 or min(w.shape) < 1 or not np.isfinite(w).all():
        raise ValueError("weight must be a non-empty finite 2D matrix")
    for label, values in (("training", x_train), ("holdout", x_holdout)):
        if values.ndim != 2 or values.shape[0] < 1 or values.shape[1] != w.shape[1]:
            raise ValueError(f"{label} activation shape is incompatible with weight")
        if not np.isfinite(values).all():
            raise ValueError(f"{label} activations contain non-finite values")
    if len(activation_data_sha256) != 64:
        raise ValueError("activation archive SHA256 is required")
    if not train_prompt_indices or not holdout_prompt_indices:
        raise ValueError("training and holdout prompt indices must be non-empty")
    if set(train_prompt_indices) & set(holdout_prompt_indices):
        raise ValueError("training and holdout prompt indices must be disjoint")
    if len(set(train_prompt_indices)) != len(train_prompt_indices) or len(set(holdout_prompt_indices)) != len(holdout_prompt_indices):
        raise ValueError("prompt indices must not contain duplicates")
    if repeats < 1 or batch_size < 1 or output_error_target <= 0:
        raise ValueError("repeats, batch size and error target must be positive")

    start = time.perf_counter()
    input_factors, output_factors = fit_output_block_factors(
        w, x_train, output_block_size, rank
    )
    input_factors = input_factors.astype(np.float16).astype(np.float32)
    output_factors = output_factors.astype(np.float16).astype(np.float32)
    build_ms = (time.perf_counter() - start) * 1000.0

    train_dense = x_train @ w.T
    holdout_dense = x_holdout @ w.T
    train_approx = apply_output_block_factors(
        x_train, input_factors, output_factors, w.shape[0]
    )
    holdout_approx = apply_output_block_factors(
        x_holdout, input_factors, output_factors, w.shape[0]
    )
    train_error = _relative_error(train_approx, train_dense)
    holdout_error = _relative_error(holdout_approx, holdout_dense)
    cosine = _cosine_similarity(holdout_approx, holdout_dense)
    max_abs = float(np.max(np.abs(holdout_approx - holdout_dense)))

    weight_approx = np.zeros_like(w.T)
    for group in range(input_factors.shape[0]):
        start_out = group * output_block_size
        stop_out = min(start_out + output_block_size, w.shape[0])
        weight_approx[:, start_out:stop_out] = (
            input_factors[group] @ output_factors[group, : stop_out - start_out].T
        )
    weight_error = _relative_error(weight_approx, w.T)

    outputs, inputs = w.shape
    group_count = input_factors.shape[0]
    dense_storage = int(w.size * 16)
    factor_storage = int((input_factors.size + output_factors.size) * 16)
    storage_ratio = dense_storage / max(factor_storage, 1)
    dense_ops_per_row = 2 * outputs * inputs
    factor_ops_per_row = 2 * rank * group_count * (inputs + output_block_size)

    timed_inputs = x_holdout[: min(batch_size, x_holdout.shape[0])]
    _ = timed_inputs @ w.T
    _ = apply_output_block_factors(
        timed_inputs, input_factors, output_factors, outputs
    )
    dense_times: list[float] = []
    factor_times: list[float] = []
    for _ in range(repeats):
        start = time.perf_counter()
        dense_now = timed_inputs @ w.T
        dense_times.append((time.perf_counter() - start) * 1000.0)
        start = time.perf_counter()
        factor_now = apply_output_block_factors(
            timed_inputs, input_factors, output_factors, outputs
        )
        factor_times.append((time.perf_counter() - start) * 1000.0)
        if not np.isfinite(dense_now).all() or not np.isfinite(factor_now).all():
            raise FloatingPointError("non-finite output during timed application")

    dense_ms = statistics.median(dense_times)
    factor_ms = statistics.median(factor_times)
    timed_batch_size = int(timed_inputs.shape[0])
    return OutputBlockSVDRecord(
        experiment=EXPERIMENT,
        model_id=model_id,
        model_revision=model_revision,
        model_file_sha256=model_file_sha256,
        layer_index=int(layer_index),
        projection=projection,
        source_shape=(outputs, inputs),
        output_block_size=int(output_block_size),
        output_block_count=int(group_count),
        rank=int(rank),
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
        dense_storage_bits=dense_storage,
        factor_storage_bits=factor_storage,
        storage_ratio=storage_ratio,
        dense_multiply_add_ops=int(timed_batch_size * dense_ops_per_row),
        factor_multiply_add_ops=int(timed_batch_size * factor_ops_per_row),
        operation_ratio=dense_ops_per_row / max(factor_ops_per_row, 1),
        timed_batch_size=timed_batch_size,
        factor_build_ms=build_ms,
        dense_apply_ms=dense_ms,
        output_block_apply_ms=factor_ms,
        apply_speedup=dense_ms / max(factor_ms, 1e-30),
        train_output_relative_error=train_error,
        holdout_output_relative_error=holdout_error,
        output_relative_error=holdout_error,
        output_cosine_similarity=cosine,
        output_max_abs_error=max_abs,
        weight_relative_fro_error=weight_error,
        output_error_target=float(output_error_target),
        meets_holdout_error_target=holdout_error <= output_error_target,
        checksum_dense_holdout=_array_sha256(holdout_dense),
        checksum_output_block_holdout=_array_sha256(holdout_approx),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-dir", type=Path, default=Path("model-sample"))
    parser.add_argument("--activation-dir", type=Path, default=Path("activation-data"))
    parser.add_argument("--projection", choices=("gate_proj", "up_proj", "down_proj"), required=True)
    parser.add_argument("--output-block-size", type=int, choices=(64, 128), required=True)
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
    split = activation_manifest["prompt_split"]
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
        train_prompt_indices=tuple(split["train_prompt_indices"]),
        holdout_prompt_indices=tuple(split["holdout_prompt_indices"]),
        train_prompt_count=int(split["train_prompt_count"]),
        holdout_prompt_count=int(split["holdout_prompt_count"]),
        output_block_size=args.output_block_size,
        rank=args.rank,
        repeats=args.repeats,
        batch_size=args.batch_size,
    )
    print(json.dumps(asdict(record), sort_keys=True))


if __name__ == "__main__":
    main()

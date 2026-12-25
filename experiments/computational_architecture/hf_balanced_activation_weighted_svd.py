"""Pass49 balanced-prompt activation-weighted low-rank projection on SmolLM2 activations.

Unlike Pass46, this method does not select input directions by activation
variance alone. It forms the dense projection outputs on training activations,
computes their optimal rank-k truncated SVD, then solves for input-side factors
that reproduce those latent outputs. Holdout prompts are not used in fitting.

For W with shape [outputs, inputs]:
    Y_train = X_train @ W.T
    Y_train ~= U_k @ S_k @ V_k.T
    A = argmin ||X_train @ A - U_k @ S_k||_F
    W.T ~= A @ V_k.T
    y ~= (x @ A) @ V_k.T

A and V_k are rounded to FP16 before both accuracy and runtime measurement.
This is an approximate activation-weighted representation, not lossless
compression. Candidate selection uses disjoint holdout output error only.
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


EXPERIMENT = "pass49_smollm2_balanced_activation_weighted_output_svd"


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


def fit_activation_weighted_factors(
    weight: np.ndarray,
    train_inputs: np.ndarray,
    rank: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return FP32 A,V factors (to be FP16-rounded by caller), train output and fit.

    The projection output SVD is the optimal rank-k approximation to the
    training output matrix. Least squares maps its left latent coordinates
    back to input features so the factor pair can be applied to new tokens.
    """
    w = np.asarray(weight, dtype=np.float32)
    x = np.asarray(train_inputs, dtype=np.float32)
    if w.ndim != 2 or min(w.shape) < 1 or not np.isfinite(w).all():
        raise ValueError("weight must be a non-empty finite 2D array")
    if x.ndim != 2 or x.shape[0] < 1 or x.shape[1] != w.shape[1]:
        raise ValueError("training activation shape is incompatible with weight")
    if not np.isfinite(x).all():
        raise ValueError("training activations contain non-finite values")
    maximum_rank = min(x.shape[0], w.shape[0])
    if rank < 1 or rank > maximum_rank:
        raise ValueError(f"rank must be in [1, {maximum_rank}]")

    train_output = x @ w.T
    left, singular, right_t = np.linalg.svd(train_output, full_matrices=False)
    target_latent = left[:, :rank] * singular[:rank]
    # A is the least-squares input-to-latent map. rcond is explicit and
    # deterministic so rank-deficient activation matrices do not amplify
    # numerical noise from discarded singular directions.
    input_factors = np.linalg.lstsq(x, target_latent, rcond=1e-6)[0]
    output_factors = right_t[:rank, :].T
    return input_factors, output_factors, train_output, target_latent @ right_t[:rank, :]


def apply_weighted_factors(
    inputs: np.ndarray,
    input_factors: np.ndarray,
    output_factors: np.ndarray,
) -> np.ndarray:
    return (inputs @ input_factors) @ output_factors.T


@dataclass(frozen=True)
class ActivationWeightedSVDRecord:
    experiment: str
    model_id: str
    model_revision: str
    model_file_sha256: str
    layer_index: int
    projection: str
    source_shape: tuple[int, int]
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
    weighted_svd_apply_ms: float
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
    checksum_weighted_svd_holdout: str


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
) -> ActivationWeightedSVDRecord:
    w = np.asarray(weight, dtype=np.float32)
    x_train = np.asarray(train_inputs, dtype=np.float32)
    x_holdout = np.asarray(holdout_inputs, dtype=np.float32)
    if w.ndim != 2 or min(w.shape) < 1 or not np.isfinite(w).all():
        raise ValueError("weight must be a non-empty finite 2D array")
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

    build_start = time.perf_counter()
    input_factors, output_factors, train_dense, _ = fit_activation_weighted_factors(
        w, x_train, rank
    )
    input_factors = input_factors.astype(np.float16).astype(np.float32)
    output_factors = output_factors.astype(np.float16).astype(np.float32)
    factor_build_ms = (time.perf_counter() - build_start) * 1000.0

    train_approx = apply_weighted_factors(x_train, input_factors, output_factors)
    holdout_dense = x_holdout @ w.T
    holdout_approx = apply_weighted_factors(x_holdout, input_factors, output_factors)
    train_error = _relative_error(train_approx, train_dense)
    holdout_error = _relative_error(holdout_approx, holdout_dense)
    cosine = _cosine_similarity(holdout_approx, holdout_dense)
    max_abs = float(np.max(np.abs(holdout_approx - holdout_dense)))

    weight_approx_t = input_factors @ output_factors.T
    weight_error = _relative_error(weight_approx_t, w.T)
    outputs, inputs = w.shape
    dense_storage = int(w.size * 16)
    factor_storage = int((input_factors.size + output_factors.size) * 16)
    storage_ratio = dense_storage / max(factor_storage, 1)
    dense_per_row = 2 * outputs * inputs
    factor_per_row = 2 * rank * (inputs + outputs)

    timed_inputs = x_holdout[:min(batch_size, x_holdout.shape[0])]
    _ = timed_inputs @ w.T
    _ = apply_weighted_factors(timed_inputs, input_factors, output_factors)
    dense_times: list[float] = []
    factor_times: list[float] = []
    for _ in range(repeats):
        start = time.perf_counter()
        dense_now = timed_inputs @ w.T
        dense_times.append((time.perf_counter() - start) * 1000.0)
        start = time.perf_counter()
        factor_now = apply_weighted_factors(timed_inputs, input_factors, output_factors)
        factor_times.append((time.perf_counter() - start) * 1000.0)
        if not np.isfinite(dense_now).all() or not np.isfinite(factor_now).all():
            raise FloatingPointError("non-finite output during timed application")

    dense_apply_ms = statistics.median(dense_times)
    weighted_apply_ms = statistics.median(factor_times)
    timed_batch_size = int(timed_inputs.shape[0])
    return ActivationWeightedSVDRecord(
        experiment=EXPERIMENT,
        model_id=model_id,
        model_revision=model_revision,
        model_file_sha256=model_file_sha256,
        layer_index=int(layer_index),
        projection=projection,
        source_shape=(outputs, inputs),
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
        dense_multiply_add_ops=int(timed_batch_size * dense_per_row),
        factor_multiply_add_ops=int(timed_batch_size * factor_per_row),
        operation_ratio=dense_per_row / max(factor_per_row, 1),
        timed_batch_size=timed_batch_size,
        factor_build_ms=factor_build_ms,
        dense_apply_ms=dense_apply_ms,
        weighted_svd_apply_ms=weighted_apply_ms,
        apply_speedup=dense_apply_ms / max(weighted_apply_ms, 1e-30),
        train_output_relative_error=train_error,
        holdout_output_relative_error=holdout_error,
        output_relative_error=holdout_error,
        output_cosine_similarity=cosine,
        output_max_abs_error=max_abs,
        weight_relative_fro_error=weight_error,
        output_error_target=float(output_error_target),
        meets_holdout_error_target=holdout_error <= output_error_target,
        checksum_dense_holdout=_array_sha256(holdout_dense),
        checksum_weighted_svd_holdout=_array_sha256(holdout_approx),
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
        rank=args.rank,
        repeats=args.repeats,
        batch_size=args.batch_size,
    )
    print(json.dumps(asdict(record), sort_keys=True))


if __name__ == "__main__":
    main()

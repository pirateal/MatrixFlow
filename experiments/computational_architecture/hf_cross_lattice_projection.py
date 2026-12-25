"""Pass43: shared-local-basis cross-lattice projection for real model weights.

A matrix is reshaped into output-cell x input-cell x local-output x local-input.
One local output basis and one local input basis are shared by every outer cell;
each outer cell stores a small interaction core. Sparse signed-INT4 residuals
correct selected entries. This is an approximate BF16/FP16/INT4 numerical method,
not GF(16) field arithmetic or lossless arbitrary-matrix compression.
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


def _dominant_basis(unfolding: np.ndarray, rank: int) -> np.ndarray:
    """Return the top-rank left singular vectors via a small Gram matrix."""
    gram = unfolding @ unfolding.T
    gram = (gram + gram.T) * np.float32(0.5)
    values, vectors = np.linalg.eigh(gram)
    order = np.argsort(values)[::-1][:rank]
    return np.asarray(vectors[:, order], dtype=np.float32)


def shared_local_bases(weight: np.ndarray, block_size: int, rank: int):
    m, n = weight.shape
    if m % block_size or n % block_size:
        raise ValueError(
            f"block_size {block_size} must divide both matrix dimensions {m}x{n}"
        )
    if rank < 1 or rank > block_size:
        raise ValueError(f"rank must be in [1, {block_size}]")
    out_blocks, in_blocks = m // block_size, n // block_size
    blocks = weight.reshape(out_blocks, block_size, in_blocks, block_size)
    blocks = blocks.transpose(0, 2, 1, 3)

    out_unfolding = blocks.transpose(2, 0, 1, 3).reshape(block_size, -1)
    in_unfolding = blocks.transpose(3, 0, 1, 2).reshape(block_size, -1)
    u = _dominant_basis(out_unfolding, rank)
    v = _dominant_basis(in_unfolding, rank)
    cores = np.einsum("pi,abpq,qj->abij", u, blocks, v, optimize=True)
    return u, v, cores, blocks


def reconstruct(u: np.ndarray, v: np.ndarray, cores: np.ndarray) -> np.ndarray:
    out_blocks, in_blocks, _, _ = cores.shape
    block_size = u.shape[0]
    block_tensor = np.einsum(
        "pi,abij,qj->abpq", u, cores, v, optimize=True
    )
    return block_tensor.transpose(0, 2, 1, 3).reshape(
        out_blocks * block_size, in_blocks * block_size
    )


def apply_cross_lattice(
    inputs: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    cores: np.ndarray,
    residual_rows: np.ndarray,
    residual_cols: np.ndarray,
    residual_q: np.ndarray,
    residual_scale: float,
) -> np.ndarray:
    block_size = u.shape[0]
    in_blocks = cores.shape[1]
    z = np.stack(
        [
            inputs[:, index * block_size : (index + 1) * block_size] @ v
            for index in range(in_blocks)
        ],
        axis=0,
    )
    latent = np.einsum("bkr,abqr->akq", z, cores, optimize=True)
    output_blocks = np.matmul(latent, u.T)
    output = output_blocks.transpose(1, 0, 2).reshape(inputs.shape[0], -1)
    if residual_q.size:
        residual_values = residual_q.astype(np.float32) * residual_scale
        for batch_index in range(inputs.shape[0]):
            np.add.at(
                output[batch_index],
                residual_rows,
                inputs[batch_index, residual_cols] * residual_values,
            )
    return output


@dataclass(frozen=True)
class CrossLatticeRecord:
    experiment: str
    model_id: str
    model_revision: str
    model_file_sha256: str
    layer_index: int
    projection: str
    source_shape: tuple[int, int]
    block_size: int
    output_blocks: int
    input_blocks: int
    rank: int
    residual_density_requested: float
    residual_nonzeros: int
    actual_residual_density: float
    factor_dtype: str
    residual_dtype: str
    residual_scale: float
    dense_storage_bits: int
    shared_basis_storage_bits: int
    interaction_core_storage_bits: int
    residual_storage_bits: int
    residual_index_bits: int
    total_factor_residual_storage_bits: int
    storage_ratio: float
    dense_multiply_add_ops: int
    cross_lattice_multiply_add_ops: int
    operation_ratio: float
    batch_size: int
    input_distribution: str
    activation_rows: int
    activation_data_sha256: str
    factor_build_ms: float
    residual_extract_ms: float
    dense_apply_ms: float
    cross_lattice_apply_ms: float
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
    block_size: int,
    rank: int,
    residual_density: float,
    repeats: int = 5,
    batch_size: int = 32,
    output_error_target: float = 0.01,
    seed: int = 42042,
    activation_inputs: np.ndarray | None = None,
    activation_data_sha256: str = "",
    experiment_name: str = "pass43_hf_cross_lattice_shared_local_bases_int4_residual",
) -> CrossLatticeRecord:
    w = np.asarray(weight, dtype=np.float32)
    if w.ndim != 2 or not np.isfinite(w).all():
        raise ValueError("weight must be a finite 2D matrix")
    m, n = w.shape
    if not 0.0 <= residual_density <= 0.10:
        raise ValueError("residual_density must be between 0 and 0.10")
    if repeats < 1 or batch_size < 1 or output_error_target <= 0:
        raise ValueError("repeats, batch_size and output_error_target must be positive")

    start = time.perf_counter()
    u, v, cores, _ = shared_local_bases(w, block_size, rank)
    # Round-trip the persisted factors through FP16 before reconstruction and
    # timed apply; this makes the numerical path match the 16-bit storage model.
    u = u.astype(np.float16).astype(np.float32)
    v = v.astype(np.float16).astype(np.float32)
    cores = cores.astype(np.float16).astype(np.float32)
    base = reconstruct(u, v, cores)
    factor_build_ms = (time.perf_counter() - start) * 1000.0

    residual_start = time.perf_counter()
    total = m * n
    residual_count = int(round(total * residual_density))
    error = w - base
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
    weight_delta = reconstructed - w
    weight_relative_error = float(
        np.linalg.norm(weight_delta) / max(float(np.linalg.norm(w)), 1e-30)
    )
    weight_max_abs_error = float(np.max(np.abs(weight_delta)))

    if activation_inputs is None:
        rng = np.random.default_rng(seed + block_size * 101 + rank)
        inputs = rng.standard_normal((batch_size, n), dtype=np.float32)
        input_distribution = "gaussian_reference"
        activation_rows = 0
        activation_hash = ""
    else:
        inputs = np.asarray(activation_inputs, dtype=np.float32)
        if inputs.ndim != 2 or inputs.shape[0] < 1 or inputs.shape[1] != n or not np.isfinite(inputs).all():
            raise ValueError("activation inputs have invalid shape or values")
        if len(activation_data_sha256) != 64:
            raise ValueError("real activation inputs require a SHA256 archive digest")
        input_distribution = "smollm2_layer15_forward_activation"
        activation_rows = int(inputs.shape[0])
        activation_hash = activation_data_sha256
    timed_inputs = inputs[: min(batch_size, inputs.shape[0])]
    dense_output = inputs @ w.T

    def factor_apply(x: np.ndarray) -> np.ndarray:
        return apply_cross_lattice(x, u, v, cores, rows, cols, residual_q, scale)

    factor_output = factor_apply(inputs)
    output_delta = factor_output - dense_output
    output_relative_error = float(
        np.linalg.norm(output_delta)
        / max(float(np.linalg.norm(dense_output)), 1e-30)
    )
    denom = float(np.linalg.norm(factor_output) * np.linalg.norm(dense_output))
    output_cosine = float(
        np.sum(factor_output * dense_output) / max(denom, 1e-30)
    )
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
    out_blocks, in_blocks = m // block_size, n // block_size
    row_bits, col_bits = max(1, (m - 1).bit_length()), max(1, (n - 1).bit_length())
    dense_storage = total * 16
    basis_storage = (block_size * rank * 2) * 16
    core_storage = out_blocks * in_blocks * rank * rank * 16
    index_storage = residual_count * (row_bits + col_bits)
    residual_storage = residual_count * 4 + index_storage + (32 if residual_count else 0)
    total_storage = basis_storage + core_storage + residual_storage
    timed_batch_size = int(timed_inputs.shape[0])
    dense_ops = 2 * timed_batch_size * total
    factor_ops = 2 * timed_batch_size * (
        n * rank + out_blocks * in_blocks * rank * rank + m * rank + residual_count
    )
    digest = hashlib.sha256(dense_output.tobytes()).hexdigest()

    return CrossLatticeRecord(
        experiment=experiment_name,
        model_id=model_id,
        model_revision=model_revision,
        model_file_sha256=model_file_sha256,
        layer_index=int(layer_index),
        projection=projection,
        source_shape=(m, n),
        block_size=int(block_size),
        output_blocks=out_blocks,
        input_blocks=in_blocks,
        rank=int(rank),
        residual_density_requested=float(residual_density),
        residual_nonzeros=residual_count,
        actual_residual_density=residual_count / total,
        factor_dtype="float16",
        residual_dtype="signed_int4",
        residual_scale=scale,
        dense_storage_bits=dense_storage,
        shared_basis_storage_bits=basis_storage,
        interaction_core_storage_bits=core_storage,
        residual_storage_bits=residual_storage,
        residual_index_bits=index_storage,
        total_factor_residual_storage_bits=total_storage,
        storage_ratio=dense_storage / total_storage,
        dense_multiply_add_ops=dense_ops,
        cross_lattice_multiply_add_ops=factor_ops,
        operation_ratio=dense_ops / factor_ops,
        batch_size=timed_batch_size,
        input_distribution=input_distribution,
        activation_rows=activation_rows,
        activation_data_sha256=activation_hash,
        factor_build_ms=factor_build_ms,
        residual_extract_ms=residual_extract_ms,
        dense_apply_ms=dense_apply_ms,
        cross_lattice_apply_ms=factor_apply_ms,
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
    parser.add_argument(
        "--projection", choices=("gate_proj", "up_proj", "down_proj"), required=True
    )
    parser.add_argument("--block-size", type=int, choices=(64, 96), required=True)
    parser.add_argument("--rank", type=int, required=True)
    parser.add_argument("--residual-density", type=float, required=True)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--activation-dir", type=Path, default=None)
    parser.add_argument(
        "--experiment-name",
        choices=("pass43_hf_cross_lattice_shared_local_bases_int4_residual", "pass45_hf_cross_lattice_rank_residual_refinement"),
        default="pass43_hf_cross_lattice_shared_local_bases_int4_residual",
    )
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
        block_size=args.block_size,
        rank=args.rank,
        residual_density=args.residual_density,
        repeats=args.repeats,
        activation_inputs=activation_inputs,
        activation_data_sha256=activation_sha256,
        experiment_name=args.experiment_name,
    )
    print(json.dumps(asdict(record), sort_keys=True))


if __name__ == "__main__":
    main()

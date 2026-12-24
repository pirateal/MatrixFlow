"""CPU reference for MatrixFlow Adaptive Region Execution (ARE).

This first compiler slice intentionally keeps the candidate set small and
transparent: dense FP32, symmetric row-wise INT4, and truncated-SVD factors.
It selects only from measured candidates that satisfy output-error and storage
budgets. It is a reference/evaluation harness, not a tuned accelerator.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import time
from typing import Callable

import numpy as np


@dataclass(frozen=True)
class RegionDescriptor:
    name: str
    shape: tuple[int, int]
    operation: str = "linear"
    error_budget: float = 0.03
    memory_budget_bytes: int | None = None
    calibration_profile: str = "synthetic_or_user_supplied"
    batch_size: int = 1

    def validate(self) -> None:
        if len(self.shape) != 2 or min(self.shape) <= 0:
            raise ValueError("region shape must contain two positive dimensions")
        if self.error_budget < 0:
            raise ValueError("error_budget must be non-negative")
        if self.memory_budget_bytes is not None and self.memory_budget_bytes <= 0:
            raise ValueError("memory budget must be positive")
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")


@dataclass
class CandidateResult:
    name: str
    storage_bytes: int
    output_relative_l2: float
    median_ms: float
    output: np.ndarray
    details: dict


def _relative_l2(actual: np.ndarray, reference: np.ndarray) -> float:
    denom = float(np.linalg.norm(reference))
    return float(np.linalg.norm(actual - reference) / max(denom, 1e-12))


def _dense_fit(w: np.ndarray) -> tuple[Callable, int, dict]:
    wf = np.asarray(w, dtype=np.float32).copy()
    return lambda x: np.asarray(x, dtype=np.float32) @ wf.T, wf.nbytes, {"format": "dense_fp32"}


def _int4_fit(
    w: np.ndarray, group_size: int = 64
) -> tuple[Callable, int, dict]:
    """Pack groupwise signed INT4 and multiply without materializing FP32 weights.

    The portable NumPy path unpacks to a temporary signed-int8 lane array, then
    accumulates one input group at a time with its per-row scale. A native
    SIMD/CUDA kernel should consume the packed nibbles directly.
    """
    wf = np.asarray(w, dtype=np.float32)
    rows, cols = wf.shape
    if group_size <= 0:
        raise ValueError("group_size must be positive")
    groups = (cols + group_size - 1) // group_size
    q = np.empty(wf.shape, dtype=np.int8)
    scales = np.empty((rows, groups), dtype=np.float32)
    for group, start in enumerate(range(0, cols, group_size)):
        end = min(start + group_size, cols)
        tile = wf[:, start:end]
        scale = np.maximum(np.max(np.abs(tile), axis=1) / 7.0, 1e-12)
        scales[:, group] = scale
        q[:, start:end] = np.clip(
            np.rint(tile / scale[:, None]), -8, 7
        ).astype(np.int8)

    nib = (q.astype(np.int16) & 0x0F).astype(np.uint8).ravel()
    packed = np.zeros((q.size + 1) // 2, dtype=np.uint8)
    packed[:] = nib[0::2]
    packed[:nib[1::2].size] |= nib[1::2] << 4
    storage = packed.nbytes + scales.nbytes

    def run(x):
        raw = np.empty(q.size, dtype=np.uint8)
        raw[0::2] = packed[:raw[0::2].size] & 0x0F
        raw[1::2] = (packed[:raw[1::2].size] >> 4) & 0x0F
        signed = raw.astype(np.int16)
        signed[signed >= 8] -= 16
        lanes = signed.astype(np.int8).reshape(rows, cols)
        activations = np.asarray(x, dtype=np.float32)
        output = np.zeros((activations.shape[0], rows), dtype=np.float32)
        for group, start in enumerate(range(0, cols, group_size)):
            end = min(start + group_size, cols)
            partial = activations[:, start:end] @ lanes[:, start:end].T
            output += partial * scales[:, group][None, :]
        return output

    return run, storage, {
        "format": "symmetric_int4_groupwise_packed_nibbles",
        "group_size": int(group_size),
        "groups_per_row": int(groups),
        "scale_bytes": scales.nbytes,
        "decode_temporary_bytes": int(q.size * np.dtype(np.int8).itemsize),
        "accumulator_temporary_bytes_per_batch": int(rows * 4),
        "execution_note": "Unpacks to int8 lanes and accumulates groupwise; no full FP32 weight reconstruction, but not a native nibble-dot kernel.",
    }


def _svd_fit(
    w: np.ndarray, rank: int, *, oversample: int = 8, power_iterations: int = 2,
    seed: int = 0,
) -> tuple[Callable, int, dict]:
    """Build a low-rank candidate with a deterministic randomized range finder.

    This avoids a full dense SVD for large expert matrices. Fitting is offline;
    runtime stores only the two factors. The approximation is still validated
    on held-out activations before the candidate can be selected.
    """
    wf = np.asarray(w, dtype=np.float32)
    m, n = wf.shape
    rank = max(1, min(int(rank), min(m, n)))
    width = min(rank + max(0, int(oversample)), min(m, n))
    rng = np.random.default_rng(seed)
    omega = rng.standard_normal((n, width), dtype=np.float32)
    q, _ = np.linalg.qr(wf @ omega, mode="reduced")
    for _ in range(max(0, int(power_iterations))):
        q, _ = np.linalg.qr(wf @ (wf.T @ q), mode="reduced")
    small = q.T @ wf
    ub, singular, vt = np.linalg.svd(small, full_matrices=False)
    left = (q @ ub[:, :rank] * singular[:rank]).astype(np.float32)
    right = vt[:rank].astype(np.float32)
    storage = left.nbytes + right.nbytes
    def run(x):
        return (np.asarray(x, dtype=np.float32) @ right.T) @ left.T
    return run, storage, {
        "format": "randomized_truncated_svd", "rank": rank,
        "oversample": int(oversample), "power_iterations": int(power_iterations),
        "fit_note": "Deterministic randomized range finder; fitting cost is offline.",
    }


def _mclp_fit(
    w: np.ndarray, tile_out: int = 32, tile_in: int = 32,
    rank_out: int = 8, rank_in: int = 8, alternating_passes: int = 1,
) -> tuple[Callable, int, dict]:
    """Fit a 4D cross-lattice shared-basis candidate for one matrix region.

    W is viewed as [output_cell, input_cell, local_output, local_input].
    Output and input bases are shared along their respective outer axes;
    each cell stores a small interaction core.
    """
    wf = np.asarray(w, dtype=np.float32)
    rows, cols = wf.shape
    if rows % tile_out or cols % tile_in:
        raise ValueError("MCLP tile dimensions must divide the region shape")
    if not (1 <= rank_out <= tile_out and 1 <= rank_in <= tile_in):
        raise ValueError("MCLP ranks must fit within their tile dimensions")
    nrow, ncol = rows // tile_out, cols // tile_in
    blocks = [[wf[i*tile_out:(i+1)*tile_out, j*tile_in:(j+1)*tile_in]
               for j in range(ncol)] for i in range(nrow)]

    def left_basis(matrix):
        u, _, _ = np.linalg.svd(matrix, full_matrices=False)
        return u[:, :rank_out].astype(np.float32, copy=False)

    def right_basis(matrix):
        _, _, vt = np.linalg.svd(matrix, full_matrices=False)
        return vt[:rank_in].astype(np.float32, copy=False)

    row_bases = [
        left_basis(np.concatenate(blocks[i], axis=1))
        for i in range(nrow)
    ]
    col_bases = [
        right_basis(np.concatenate([blocks[i][j] for i in range(nrow)], axis=0))
        for j in range(ncol)
    ]
    for _ in range(max(0, alternating_passes)):
        row_bases = [
            left_basis(np.concatenate(
                [blocks[i][j] @ col_bases[j].T for j in range(ncol)], axis=1))
            for i in range(nrow)
        ]
        col_bases = [
            right_basis(np.concatenate(
                [row_bases[i].T @ blocks[i][j] for i in range(nrow)], axis=0))
            for j in range(ncol)
        ]

    stored_rows = [a.astype(np.float16) for a in row_bases]
    stored_cols = [b.astype(np.float16) for b in col_bases]
    cores = np.empty((nrow, ncol, rank_out, rank_in), dtype=np.float16)
    for i in range(nrow):
        for j in range(ncol):
            cores[i, j] = row_bases[i].T @ blocks[i][j] @ col_bases[j].T

    storage = sum(a.nbytes for a in stored_rows + stored_cols) + cores.nbytes
    row_exec = [a.astype(np.float32) for a in stored_rows]
    col_exec = [b.astype(np.float32) for b in stored_cols]
    core_exec = cores.astype(np.float32)

    def run(x):
        activations = np.asarray(x, dtype=np.float32)
        input_latents = [
            activations[:, j*tile_in:(j+1)*tile_in] @ col_exec[j].T
            for j in range(ncol)
        ]
        output_cells = []
        for i in range(nrow):
            latent = np.zeros((activations.shape[0], rank_out), dtype=np.float32)
            for j in range(ncol):
                latent += input_latents[j] @ core_exec[i, j].T
            output_cells.append(latent @ row_exec[i].T)
        return np.concatenate(output_cells, axis=1)

    return run, storage, {
        "format": "4d_cross_lattice_shared_basis",
        "tile_shape": [tile_out, tile_in],
        "cell_grid": [nrow, ncol],
        "ranks": [rank_out, rank_in],
        "alternating_passes": int(alternating_passes),
        "basis_dtype": "float16",
        "core_dtype": "float16",
        "fit_note": "Offline shared-basis fitting; runtime projects input cells, applies cell cores, and expands output cells.",
    }


def _measure(fn: Callable, x: np.ndarray, warmup: int, repeats: int) -> tuple[np.ndarray, float]:
    for _ in range(warmup):
        y = fn(x)
    timings = []
    for _ in range(repeats):
        start = time.perf_counter()
        y = fn(x)
        timings.append((time.perf_counter() - start) * 1000.0)
    return np.asarray(y), float(np.median(timings))


def evaluate_region(
    descriptor: RegionDescriptor,
    weight: np.ndarray,
    activations: np.ndarray,
    *,
    svd_ranks: tuple[int, ...] = (4, 8, 16),
    warmup: int = 1,
    repeats: int = 5,
) -> dict:
    descriptor.validate()
    w = np.asarray(weight, dtype=np.float32)
    x = np.asarray(activations, dtype=np.float32)
    if w.shape != descriptor.shape:
        raise ValueError(f"weight shape {w.shape} does not match descriptor {descriptor.shape}")
    if x.ndim != 2 or x.shape[1] != w.shape[1]:
        raise ValueError("activations must be [batch, input_features]")
    if warmup < 0 or repeats < 1:
        raise ValueError("warmup must be >= 0 and repeats >= 1")

    reference, dense_bytes, _ = _dense_fit(w)
    y_ref, _ = _measure(reference, x, 0, 1)
    candidates = []
    fits = [("dense_fp32", _dense_fit(w))]
    fits.append(("int4_groupwise_g64", _int4_fit(w, group_size=64)))
    for rank in svd_ranks:
        fits.append((f"svd_rank_{rank}", _svd_fit(w, rank)))
    if w.shape[0] % 32 == 0 and w.shape[1] % 32 == 0:
        fits.append(("mclp_4d_t32_r8", _mclp_fit(w, 32, 32, 8, 8)))
    for name, (fn, storage, details) in fits:
        y, median_ms = _measure(fn, x, warmup, repeats)
        candidates.append(CandidateResult(
            name=name, storage_bytes=int(storage),
            output_relative_l2=_relative_l2(y, y_ref), median_ms=median_ms,
            output=y, details=details,
        ))

    eligible = [c for c in candidates
                if c.output_relative_l2 <= descriptor.error_budget
                and (descriptor.memory_budget_bytes is None
                     or c.storage_bytes <= descriptor.memory_budget_bytes)]
    # If timing noise is negligible, retain deterministic tie-breaking by bytes.
    selected = min(eligible, key=lambda c: (c.median_ms, c.storage_bytes, c.name)) if eligible else None
    return {
        "region": asdict(descriptor),
        "baseline": {"name": "dense_fp32", "storage_bytes": dense_bytes},
        "selected": None if selected is None else {
            "name": selected.name, "storage_bytes": selected.storage_bytes,
            "output_relative_l2": selected.output_relative_l2,
            "median_ms": selected.median_ms, "details": selected.details,
        },
        "selection_status": "selected" if selected else "no_candidate_meets_contract",
        "candidates": [{
            "name": c.name, "storage_bytes": c.storage_bytes,
            "output_relative_l2": c.output_relative_l2,
            "median_ms": c.median_ms, "details": c.details,
            "meets_error_budget": c.output_relative_l2 <= descriptor.error_budget,
            "meets_memory_budget": descriptor.memory_budget_bytes is None or c.storage_bytes <= descriptor.memory_budget_bytes,
        } for c in candidates],
        "measurement": {
            "warmup": warmup, "repeats": repeats, "batch_size": int(x.shape[0]),
            "timing_note": "CPU wall-clock reference; not a GPU performance prediction.",
            "error_note": "Output error measured on supplied activations against dense FP32.",
        },
    }

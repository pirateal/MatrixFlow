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

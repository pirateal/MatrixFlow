"""Deterministic CPU batch sweeps for MatrixFlow's multidimensional logic hypotheses.

These are software-reference experiments. They measure exactness and work performed;
they do not claim a physical hardware speedup.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np

from .codec import pack_nibbles, unpack_nibbles

FAMILIES = ("lattice", "fp4_logic", "nonlinear_tensor", "feedback")


def _base_report(family: str, batch_id: int, start: float, cases: int, **metrics):
    return {
        "family": family,
        "batch_id": batch_id,
        "status": "passed",
        "cases": cases,
        "elapsed_seconds": round(time.perf_counter() - start, 6),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "platform": platform.platform(),
        **metrics,
    }


def run_lattice_batch(batch_id: int, batch_size: int):
    start = time.perf_counter()
    shapes = ((8, 8), (8, 8, 4), (4, 4, 4, 4), (2, 4, 4, 4, 2), (2, 2, 2, 2, 2, 2))
    digest = hashlib.sha256()
    cells = packed_bytes = 0
    for case in range(batch_size):
        index = batch_id * batch_size + case
        shape = shapes[index % len(shapes)]
        rng = np.random.default_rng(0x4D460000 + index)
        tensor = rng.integers(0, 16, size=shape, dtype=np.uint8)
        packed = pack_nibbles(tensor)
        restored = unpack_nibbles(packed, tensor.size).reshape(shape)
        if not np.array_equal(tensor, restored):
            raise AssertionError(f"FP4 exact round-trip failed for case {index}, shape={shape}")
        digest.update(packed)
        cells += tensor.size
        packed_bytes += len(packed)
    return _base_report(
        "lattice", batch_id, start, batch_size, cells=cells,
        packed_bytes=packed_bytes, logical_bits=cells * 4,
        exact_round_trips=batch_size, sha256=digest.hexdigest(),
    )


def run_fp4_logic_batch(batch_id: int, batch_size: int):
    start = time.perf_counter()
    values = np.arange(16, dtype=np.uint8)
    a, b = np.meshgrid(values, values, indexing="ij")
    # Every batch independently verifies a disjoint quarter of the first operand rows.
    rows_per_batch = 16 // 4
    first = (batch_id % 4) * rows_per_batch
    rows = np.arange(first, first + rows_per_batch, dtype=np.uint8)
    aa, bb = np.meshgrid(rows, values, indexing="ij")
    total = aa.astype(np.uint16) + bb.astype(np.uint16)
    nonlinear = (aa.astype(np.uint16) * aa + 3 * bb + (aa ^ bb)) & 15
    checks = 0
    for i in range(aa.shape[0]):
        for j in range(aa.shape[1]):
            x, y = int(aa[i, j]), int(bb[i, j])
            if int((aa[i, j] & bb[i, j])) != (x & y):
                raise AssertionError("AND mismatch")
            if int((aa[i, j] ^ bb[i, j])) != (x ^ y):
                raise AssertionError("XOR mismatch")
            if int((aa[i, j] | bb[i, j])) != (x | y):
                raise AssertionError("OR mismatch")
            if int(total[i, j] & 15) != ((x + y) & 15):
                raise AssertionError("mod-16 addition mismatch")
            expected = (x * x + 3 * y + (x ^ y)) & 15
            if int(nonlinear[i, j]) != expected:
                raise AssertionError("nonlinear composition mismatch")
            checks += 5
    return _base_report(
        "fp4_logic", batch_id, start, checks, input_pairs=int(aa.size),
        truth_table_pairs=256, checked_operations=["AND", "XOR", "OR", "ADD_MOD16", "NONLINEAR_COMPOSITION"],
        exact=True, sha256=hashlib.sha256(nonlinear.tobytes()).hexdigest(),
    )


def run_nonlinear_tensor_batch(batch_id: int, batch_size: int):
    start = time.perf_counter()
    digest = hashlib.sha256()
    cells = 0
    for case in range(batch_size):
        index = batch_id * batch_size + case
        rng = np.random.default_rng(0x4E4C0000 + index)
        tensor = rng.integers(0, 16, size=(4, 4, 4, 4), dtype=np.uint8)
        # Two distinct nonlinear maps composed over the full 4-D lattice.
        first = (tensor.astype(np.uint16) ** 2 + 3 * tensor + (index & 15)) & 15
        second = (first ** 2 + 5 * first + 7) & 15
        # Independent scalar reference on selected points catches axis/broadcast mistakes.
        for flat in (0, 1, 17, 63, 127, 255):
            x = int(tensor.reshape(-1)[flat])
            y = (x * x + 3 * x + (index & 15)) & 15
            z = (y * y + 5 * y + 7) & 15
            if int(second.reshape(-1)[flat]) != z:
                raise AssertionError(f"4-D nonlinear composition mismatch in case {index}")
        digest.update(second.astype(np.uint8).tobytes())
        cells += tensor.size
    return _base_report(
        "nonlinear_tensor", batch_id, start, batch_size, tensor_shape=[4, 4, 4, 4],
        cells=cells, nonlinear_stages=2, scalar_spot_checks=batch_size * 6,
        exact=True, sha256=digest.hexdigest(),
    )


def run_feedback_batch(batch_id: int, batch_size: int):
    start = time.perf_counter()
    digest = hashlib.sha256()
    trajectories = 0
    unique_edges = set()
    for case in range(batch_size):
        rule = (batch_id * batch_size + case) & 15
        states = np.arange(16, dtype=np.uint8)
        current = states.copy()
        for _ in range(32):
            # A 4-bit nonlinear local state transition with a deterministic feedback term.
            current = (current.astype(np.uint16) ** 2 + 5 * current + rule) & 15
            trajectories += current.size
        if np.any(current > 15):
            raise AssertionError("feedback escaped FP4 state range")
        unique_edges.update((int(a), int(b)) for a, b in zip(states, current))
        digest.update(current.tobytes())
    return _base_report(
        "feedback", batch_id, start, batch_size, initial_states=16,
        iterations_per_trajectory=32, state_width_bits=4,
        state_transitions=trajectories, observed_start_end_pairs=len(unique_edges),
        exact=True, sha256=digest.hexdigest(),
    )


RUNNERS = {
    "lattice": run_lattice_batch,
    "fp4_logic": run_fp4_logic_batch,
    "nonlinear_tensor": run_nonlinear_tensor_batch,
    "feedback": run_feedback_batch,
}


def run_batch(family: str, batch_id: int, batch_size: int, output_dir: str = "batch-results"):
    if family not in RUNNERS:
        raise ValueError(f"unknown batch family {family!r}")
    if batch_id < 0 or batch_size < 1:
        raise ValueError("batch_id must be non-negative and batch_size must be positive")
    report = RUNNERS[family](batch_id, batch_size)
    folder = Path(output_dir)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{family}-{batch_id:03d}.json"
    path.write_text(json.dumps(report, indent=2) + "\\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description="Run a deterministic MatrixFlow CPU research batch")
    parser.add_argument("--family", required=True, choices=FAMILIES)
    parser.add_argument("--batch-id", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--output-dir", default="batch-results")
    args = parser.parse_args()
    print(json.dumps(run_batch(args.family, args.batch_id, args.batch_size, args.output_dir), indent=2))


if __name__ == "__main__":
    main()

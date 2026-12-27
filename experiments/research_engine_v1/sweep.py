#!/usr/bin/env python3
"""Deterministic lattice and CPU-baseline sweep for MatrixFlow Research Engine v1."""
from __future__ import annotations
import hashlib, json, time
from pathlib import Path
import numpy as np
from engine import make_lattice, nonlinear_lattice, z16_tiled_matmul

OUT = Path("matrixflow-research-results")
OUT.mkdir(parents=True, exist_ok=True)

def entropy16(values):
    counts = np.bincount(np.asarray(values, dtype=np.uint8).ravel(), minlength=16)
    p = counts[counts > 0] / counts.sum()
    return float(-(p * np.log2(p)).sum())

def nonlinear_candidates(x):
    prev = np.roll(x, 1, axis=-1).astype(np.uint16)
    v = x.astype(np.uint16)
    return {
        "quadratic_neighbor": ((v*v + 3*v + prev) & 15).astype(np.uint8),
        "xor_neighbor": (v ^ prev).astype(np.uint8),
        "affine_neighbor": ((5*v + 7*prev + 3) & 15).astype(np.uint8),
        "cubic_neighbor": ((v*v*v + 5*prev + v) & 15).astype(np.uint8),
    }

def matrix_baseline(size, seed):
    rng = np.random.default_rng(seed)
    a = rng.integers(0, 16, (size, size), dtype=np.uint8)
    b = rng.integers(0, 16, (size, size), dtype=np.uint8)
    t0 = time.perf_counter()
    ref = (a.astype(np.uint32) @ b.astype(np.uint32)) & 15
    elapsed = time.perf_counter() - t0
    return a, b, ref, elapsed

def run():
    shapes = [(8,8), (8,8,8), (4,4,4,4), (2,2,2,2,2,2)]
    lattice_rows = []
    for i, shape in enumerate(shapes):
        x = make_lattice(shape, seed=4100+i)
        row = {"shape": list(shape), "elements": int(x.size),
               "bytes_uint8": int(x.nbytes),
               "sha256": hashlib.sha256(x.tobytes()).hexdigest(),
               "input_entropy_bits_per_symbol": entropy16(x)}
        candidates = {}
        for name, y in nonlinear_candidates(x).items():
            candidates[name] = {
                "output_entropy_bits_per_symbol": entropy16(y),
                "unique_symbols": int(np.unique(y).size),
                "exact_elementwise_reversible": bool(np.array_equal(y, x)),
                "output_sha256": hashlib.sha256(y.tobytes()).hexdigest()
            }
        row["nonlinear_candidates"] = candidates
        lattice_rows.append(row)

    matrix_rows = []
    for size in (64, 128, 192):
        a, b, ref, baseline_s = matrix_baseline(size, seed=900+size)
        for tile in (8, 16, 32, 64):
            t0 = time.perf_counter()
            acc = np.zeros((size, size), dtype=np.uint32)
            for k in range(0, size, tile):
                e = min(k+tile, size)
                acc += a[:, k:e].astype(np.uint32) @ b[k:e, :].astype(np.uint32)
            elapsed = time.perf_counter() - t0
            matrix_rows.append({
                "size": size, "tile": tile,
                "baseline_numpy_seconds": baseline_s,
                "tiled_seconds": elapsed,
                "speed_ratio_baseline_over_tiled": baseline_s / elapsed if elapsed else None,
                "exact_vs_baseline": bool(np.array_equal(ref, acc & 15)),
                "operations_estimate": 2 * size**3
            })

    results = {
        "schema": "matrixflow.research-sweep.v1",
        "created_unix": time.time(),
        "numpy": np.__version__,
        "lattice_sweeps": lattice_rows,
        "z16_cpu_baselines": matrix_rows,
        "interpretation": [
            "Entropy and unique-symbol counts describe output distributions, not information preservation.",
            "The nonlinear maps are not assumed invertible; hashes make runs reproducible.",
            "The NumPy baseline and tiled variant both use uint32 accumulation modulo 16.",
            "Timings are single-run exploratory measurements; repeat on stable hosts before performance claims."
        ]
    }
    results["status"] = "PASS" if all(r["exact_vs_baseline"] for r in matrix_rows) else "FAIL"
    (OUT / "sweep.json").write_text(json.dumps(results, indent=2) + "\n")
    with (OUT / "sweep_history.jsonl").open("a") as f:
        f.write(json.dumps(results, separators=(",", ":")) + "\n")
    print(json.dumps({"status": results["status"],
                      "lattice_shapes": len(lattice_rows),
                      "nonlinear_candidates": 4,
                      "matrix_comparisons": len(matrix_rows),
                      "output": str(OUT / "sweep.json")}, indent=2))
    return 0 if results["status"] == "PASS" else 1

if __name__ == "__main__":
    raise SystemExit(run())

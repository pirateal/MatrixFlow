#!/usr/bin/env python3
"""Deterministic CPU row-sharded GEMM test for MatrixFlow."""
from __future__ import annotations
import argparse, glob, hashlib, json, sys, time
from pathlib import Path
import numpy as np

PROTOCOL = "MF-DIST-GEMM-v1"

def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")

def write_envelope(path, payload):
    digest = hashlib.sha256(canonical(payload)).hexdigest()
    Path(path).write_text(json.dumps({"payload": payload, "sha256": digest}, indent=2) + "\n")
    return digest

def read_envelope(path):
    env = json.loads(Path(path).read_text())
    if not isinstance(env, dict) or "payload" not in env or "sha256" not in env:
        raise ValueError(f"{path}: malformed envelope")
    digest = hashlib.sha256(canonical(env["payload"])).hexdigest()
    if digest != env["sha256"]:
        raise ValueError(f"{path}: SHA-256 mismatch")
    return env["payload"], digest

def load_input(path):
    p, digest = read_envelope(path)
    if p.get("protocol") != PROTOCOL:
        raise ValueError("unsupported input protocol")
    n = int(p["size"])
    a, b = np.asarray(p["A"], dtype=np.int64), np.asarray(p["B"], dtype=np.int64)
    ref = np.asarray(p["reference"], dtype=np.int64)
    if a.shape != (n, n) or b.shape != (n, n) or ref.shape != (n, n):
        raise ValueError("input matrix shape mismatch")
    if np.any(a < 0) or np.any(a > 15) or np.any(b < 0) or np.any(b > 15):
        raise ValueError("operands outside unsigned FP4-like range 0..15")
    return p, digest, a, b, ref

def row_range(n, index, count):
    if count < 1 or index < 0 or index >= count:
        raise ValueError("invalid worker index/count")
    start, stop = index * n // count, (index + 1) * n // count
    if start == stop:
        raise ValueError("empty worker partition")
    return start, stop

def prepare(args):
    rng = np.random.default_rng(args.seed)
    a = rng.integers(0, 16, (args.size, args.size), dtype=np.int16)
    b = rng.integers(0, 16, (args.size, args.size), dtype=np.int16)
    # FP4-like operands are widened to int64 for exact multiply/accumulate.
    ref = a.astype(np.int64) @ b.astype(np.int64)
    payload = {
        "protocol": PROTOCOL, "operation": "integer GEMM C = A @ B",
        "size": args.size, "seed": args.seed,
        "operand_encoding": "unsigned 4-bit-like values 0..15",
        "accumulator": "int64 exact accumulation",
        "A": a.astype(int).tolist(), "B": b.astype(int).tolist(),
        "reference": ref.astype(int).tolist(),
    }
    digest = write_envelope(args.output, payload)
    print(json.dumps({"status": "prepared", "shape": [args.size, args.size],
                      "input_sha256": digest}, indent=2))

def worker(args):
    _, input_digest, a, b, _ = load_input(args.input)
    start, stop = row_range(a.shape[0], args.worker_index, args.workers)
    began = time.perf_counter()
    partial = a[start:stop, :] @ b
    elapsed = time.perf_counter() - began
    payload = {
        "protocol": PROTOCOL, "worker_index": args.worker_index,
        "worker_name": args.worker_name, "workers": args.workers,
        "input_sha256": input_digest, "matrix_shape": list(a.shape),
        "rows": [start, stop], "partial_shape": list(partial.shape),
        "partial_result": partial.astype(int).tolist(),
        "multiply_accumulate_count": int(partial.shape[0] * a.shape[1] * b.shape[1]),
        "compute_seconds": round(elapsed, 8),
    }
    digest = write_envelope(args.output, payload)
    print(json.dumps({"status": "worker-computed", "worker": args.worker_name,
                      "rows": [start, stop], "partial_shape": list(partial.shape),
                      "multiply_accumulate_count": payload["multiply_accumulate_count"],
                      "compute_seconds": payload["compute_seconds"],
                      "result_sha256": digest}, indent=2))

def aggregate(args):
    _, input_digest, a, b, reference = load_input(args.input)
    paths = sorted(glob.glob(args.results_glob))
    if len(paths) != args.workers:
        raise ValueError(f"expected {args.workers} result files, found {len(paths)}: {paths}")
    output = np.empty((a.shape[0], b.shape[1]), dtype=np.int64)
    coverage, seen, stats = np.zeros(a.shape[0], dtype=np.int8), set(), []
    for path in paths:
        p, result_digest = read_envelope(path)
        if p.get("protocol") != PROTOCOL or p.get("input_sha256") != input_digest:
            raise ValueError(f"{path}: protocol/input checksum mismatch")
        index = int(p["worker_index"])
        if index in seen:
            raise ValueError(f"duplicate worker index {index}")
        seen.add(index)
        if int(p.get("workers", -1)) != args.workers:
            raise ValueError(f"{path}: worker-count metadata mismatch")
        start, stop = row_range(a.shape[0], index, args.workers)
        if p.get("rows") != [start, stop]:
            raise ValueError(f"worker {index}: unexpected row range")
        partial = np.asarray(p["partial_result"], dtype=np.int64)
        if partial.shape != (stop - start, b.shape[1]) or np.any(coverage[start:stop]):
            raise ValueError(f"worker {index}: partial shape or overlapping rows")
        output[start:stop, :] = partial
        coverage[start:stop] += 1
        stats.append({
            "worker_index": index, "worker_name": p.get("worker_name"),
            "rows": p["rows"], "multiply_accumulate_count": int(p["multiply_accumulate_count"]),
            "compute_seconds": float(p["compute_seconds"]), "result_sha256": result_digest,
        })
    if not np.all(coverage == 1):
        raise ValueError("output rows are missing or assigned more than once")
    if not np.array_equal(a @ b, reference):
        raise ValueError("serial reference failed independent recomputation")
    if not np.array_equal(output, reference):
        mismatch = np.argwhere(output != reference)
        raise ValueError(f"distributed GEMM mismatch at {mismatch[0].tolist()}")
    stats.sort(key=lambda x: x["worker_index"])
    macs = int(a.shape[0] * a.shape[1] * b.shape[1])
    result_digest = hashlib.sha256(canonical(output.astype(int).tolist())).hexdigest()
    report = {
        "status": "passed", "protocol": PROTOCOL,
        "operation": "integer GEMM C = A @ B", "matrix_shape": list(output.shape),
        "workers": args.workers, "operand_range": [0, 15],
        "accumulator": "int64 exact accumulation",
        "rows_verified": int(np.count_nonzero(coverage)),
        "multiply_accumulate_count": macs, "two_flop_convention_operations": 2 * macs,
        "serial_reference_match": True, "all_rows_covered_exactly_once": True,
        "input_sha256": input_digest, "result_sha256": result_digest,
        "worker_stats": stats,
        "timing_note": "Worker compute times exclude runner startup and artifact transfer; no speedup claim is made.",
    }
    Path(args.output).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--size", type=int, default=64)
    p.add_argument("--seed", type=int, default=20261226)
    p.add_argument("--output", default="matrix-input.json")
    p.set_defaults(func=prepare)
    p = sub.add_parser("worker")
    p.add_argument("--input", required=True)
    p.add_argument("--worker-index", type=int, required=True)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--worker-name", default=None)
    p.add_argument("--output", required=True)
    p.set_defaults(func=worker)
    p = sub.add_parser("aggregate")
    p.add_argument("--input", required=True)
    p.add_argument("--results-glob", required=True)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--output", default="distributed-matmul-report.json")
    p.set_defaults(func=aggregate)
    args = parser.parse_args()
    if args.command == "prepare" and args.size < 2:
        parser.error("--size must be at least 2")
    if args.command == "worker" and not args.worker_name:
        args.worker_name = f"cpu-worker-{args.worker_index}"
    try:
        args.func(args)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise

if __name__ == "__main__":
    main()

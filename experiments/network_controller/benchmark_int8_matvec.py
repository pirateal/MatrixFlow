#!/usr/bin/env python3
"""Same-host benchmark of MatrixFlow INT8 MatVec Python and native-C paths."""
from __future__ import annotations

import argparse
import json
import platform
import statistics
import time

from compute_queue_worker import (
    compute_int8_matvec,
    compute_int8_matvec_native,
    load_native_matvec,
    make_task_payload,
    native_matvec_backend,
)


def time_batch(function, payload: bytes, iterations: int) -> int:
    started = time.perf_counter_ns()
    expected = None
    for _ in range(iterations):
        result = function(payload)
        if expected is None:
            expected = result
        elif result != expected:
            raise RuntimeError("benchmark function returned non-deterministic output")
    return time.perf_counter_ns() - started


def benchmark(
    library_path: str,
    *,
    rows: int,
    columns: int,
    iterations: int,
    repeats: int,
    seed: int,
) -> dict:
    if iterations < 1 or repeats < 3:
        raise ValueError("iterations must be positive and repeats must be at least 3")
    kernel, library = load_native_matvec(library_path)
    if kernel is None or library is None:
        raise RuntimeError("native shared library failed to load")

    payload = make_task_payload(seed, rows=rows, columns=columns)
    reference = compute_int8_matvec(payload)
    native = compute_int8_matvec_native(payload, kernel)
    if native != reference:
        raise RuntimeError("native result differs from Python reference before timing")

    # Warm both implementations before collecting paired samples.
    for _ in range(5):
        compute_int8_matvec(payload)
        compute_int8_matvec_native(payload, kernel)

    python_samples = []
    native_samples = []
    for repeat in range(repeats):
        # Reverse order on alternate rounds to reduce systematic order bias.
        if repeat % 2 == 0:
            python_ns = time_batch(compute_int8_matvec, payload, iterations)
            native_ns = time_batch(
                lambda data: compute_int8_matvec_native(data, kernel),
                payload,
                iterations,
            )
        else:
            native_ns = time_batch(
                lambda data: compute_int8_matvec_native(data, kernel),
                payload,
                iterations,
            )
            python_ns = time_batch(compute_int8_matvec, payload, iterations)
        python_samples.append(python_ns / iterations)
        native_samples.append(native_ns / iterations)

    python_median = statistics.median(python_samples)
    native_median = statistics.median(native_samples)
    result = {
        "cpu": platform.processor() or platform.machine(),
        "platform": platform.platform(),
        "rows": rows,
        "columns": columns,
        "input_bytes": len(payload),
        "iterations_per_sample": iterations,
        "repeats": repeats,
        "python_reference_ns_per_matvec_median": round(python_median, 1),
        "native_c_backend": native_matvec_backend(library),
        "native_c_ns_per_matvec_median": round(native_median, 1),
        "native_c_speedup_vs_python": round(python_median / native_median, 3),
        "native_result_matches_python": native == reference,
        "output_bytes": len(native),
        "sample_python_ns": [round(value, 1) for value in python_samples],
        "sample_native_ns": [round(value, 1) for value in native_samples],
    }
    # Keep the library alive for the duration of the native calls.
    assert library is not None
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", required=True)
    parser.add_argument("--rows", type=int, default=128)
    parser.add_argument("--columns", type=int, default=128)
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20261226)
    parser.add_argument("--output")
    args = parser.parse_args()

    result = benchmark(
        args.library,
        rows=args.rows,
        columns=args.columns,
        iterations=args.iterations,
        repeats=args.repeats,
        seed=args.seed,
    )
    print("MFC_INT8_MATVEC_BENCHMARK=" + json.dumps(result, sort_keys=True), flush=True)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as output:
            json.dump(result, output, indent=2, sort_keys=True)
            output.write("\n")
    print("MFC_INT8_MATVEC_BENCHMARK=PASS", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

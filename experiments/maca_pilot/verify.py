#!/usr/bin/env python3
"""Runner B: validate a constrained proposal against a deterministic dense reference."""
import argparse
import json
import statistics
import time
import numpy as np

ALLOWED_BLOCKS = (8, 16, 32, 64)

def dense(a, b):
    return a @ b

def row_blocked(a, b, block_rows):
    out = np.empty((a.shape[0], b.shape[1]), dtype=np.int32)
    for start in range(0, a.shape[0], block_rows):
        stop = min(start + block_rows, a.shape[0])
        out[start:stop] = a[start:stop] @ b
    return out

def median_ms(fn, repeats=7):
    samples = []
    for _ in range(repeats):
        start = time.perf_counter_ns()
        fn()
        samples.append((time.perf_counter_ns() - start) / 1e6)
    return statistics.median(samples)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    with open(args.candidate, encoding="utf-8") as f:
        proposal = json.load(f)

    candidate = proposal.get("candidate", {})
    strategy = candidate.get("strategy")
    block = candidate.get("block_rows")
    if strategy != "row_blocked_int32" or block not in ALLOWED_BLOCKS:
        raise SystemExit("Rejected: candidate is outside the verifier allowlist")

    rng = np.random.default_rng(20261228)
    # Values stay small enough that int32 accumulation is exact for this workload.
    a = rng.integers(-8, 8, size=(512, 384), dtype=np.int32)
    b = rng.integers(-8, 8, size=(384, 256), dtype=np.int32)
    reference = dense(a, b)
    actual = row_blocked(a, b, block)
    correct = bool(np.array_equal(reference, actual))
    if not correct:
        raise SystemExit("Candidate failed exact equality against dense reference")

    # Warm up both paths before timing. Correctness is a hard gate; speed is measured,
    # never assumed. Small timing differences are not treated as robust general gains.
    dense_fn = lambda: dense(a, b)
    candidate_fn = lambda: row_blocked(a, b, block)
    dense_fn()
    candidate_fn()
    dense_time = median_ms(dense_fn)
    candidate_time = median_ms(candidate_fn)

    report = {
        "schema_version": 1,
        "proposal_source": proposal.get("proposal_source", "unknown"),
        "proposal_reason": proposal.get("reason", ""),
        "candidate": candidate,
        "workload": {"a_shape": list(a.shape), "b_shape": list(b.shape), "dtype": "int32", "seed": 20261228},
        "correct": correct,
        "max_absolute_error": int(np.max(np.abs(reference - actual))),
        "dense_median_ms": dense_time,
        "candidate_median_ms": candidate_time,
        "selected_over_baseline": bool(correct and candidate_time < dense_time),
        "note": "One hosted-runner microbenchmark; timing is noisy and does not establish a general speedup."
    }
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))

if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Runner B: verify AI proposal and run a bounded row-block kernel tournament."""
import argparse
import json
import platform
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


def samples_ms(fn, repeats=11):
    values = []
    for _ in range(repeats):
        start = time.perf_counter_ns()
        fn()
        values.append((time.perf_counter_ns() - start) / 1e6)
    return values


def robust_stats(values):
    median = statistics.median(values)
    deviations = [abs(x - median) for x in values]
    return {
        "median_ms": median,
        "mad_ms": statistics.median(deviations),
        "min_ms": min(values),
        "max_ms": max(values),
        "samples_ms": values,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--hardware", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    with open(args.candidate, encoding="utf-8") as f:
        proposal = json.load(f)
    with open(args.hardware, encoding="utf-8") as f:
        hardware = json.load(f)

    candidate = proposal.get("candidate", {})
    block = candidate.get("block_rows")
    if candidate.get("strategy") != "row_blocked_int32" or block not in ALLOWED_BLOCKS:
        raise SystemExit("Rejected: candidate is outside verifier allowlist")

    rng = np.random.default_rng(20261228)
    a = rng.integers(-8, 8, size=(512, 384), dtype=np.int32)
    b = rng.integers(-8, 8, size=(384, 256), dtype=np.int32)
    reference = dense(a, b)

    # Hard correctness gate for the AI-proposed candidate and every tournament entry.
    candidate_output = row_blocked(a, b, block)
    if not np.array_equal(reference, candidate_output):
        raise SystemExit("AI proposal failed exact equality")
    tournament = []
    for rows in ALLOWED_BLOCKS:
        output = row_blocked(a, b, rows)
        exact = bool(np.array_equal(reference, output))
        if not exact:
            raise SystemExit(f"Tournament candidate {rows} failed exact equality")
        fn = lambda rows=rows: row_blocked(a, b, rows)
        fn()
        timing = robust_stats(samples_ms(fn))
        tournament.append({
            "block_rows": rows,
            "correct": exact,
            **timing,
        })

    dense_fn = lambda: dense(a, b)
    dense_fn()
    dense_timing = robust_stats(samples_ms(dense_fn))
    winner = min(tournament, key=lambda item: item["median_ms"])
    relative = (winner["median_ms"] / dense_timing["median_ms"] - 1.0) * 100.0

    report = {
        "schema_version": 2,
        "proposal_source": proposal.get("proposal_source", "unknown"),
        "proposal_reason": proposal.get("reason", ""),
        "candidate": candidate,
        "candidate_selected_by_tournament": candidate.get("block_rows") == winner["block_rows"],
        "workload": {
            "a_shape": list(a.shape),
            "b_shape": list(b.shape),
            "dtype": "int32",
            "seed": 20261228,
            "numpy_version": np.__version__,
            "python_version": platform.python_version(),
        },
        "correct": True,
        "max_absolute_error": int(np.max(np.abs(reference - candidate_output))),
        "hardware_profile": hardware,
        "tournament": {
            "repeats_per_candidate": 11,
            "dense": dense_timing,
            "dense_median_ms": dense_timing["median_ms"],
            "candidates": tournament,
            "winner_block_rows": winner["block_rows"],
            "winner_median_ms": winner["median_ms"],
            "winner_vs_dense_percent": relative,
            "interpretation": "Negative means faster than dense; one-runner result is exploratory, not a general performance claim."
        },
    }
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

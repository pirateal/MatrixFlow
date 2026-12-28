#!/usr/bin/env python3
"""Validate the compact MatrixFlow cache working-set benchmark JSON."""
import json
import sys

if len(sys.argv) != 2:
    raise SystemExit("usage: validate_cache_results.py cache-results.json")
with open(sys.argv[1], "r", encoding="utf-8") as stream:
    report = json.load(stream)
assert report.get("schema") == "matrixflow-cache-working-set-v1"
assert report.get("clock") == "CLOCK_MONOTONIC"
assert report.get("pointer_type") == "dependent_nonlinear_permutation_chain"
assert report.get("cycle_validation") == "verified_full_cycle"
assert report.get("repeats") == 3
profiles = report.get("profiles")
assert isinstance(profiles, list) and len(profiles) == 13
sizes = [p["working_set_bytes"] for p in profiles]
assert sizes == sorted(set(sizes)), "working-set sizes must be strictly increasing"
assert all((n & (n - 1)) == 0 for n in sizes), "profiles must use power-of-two sizes"
for item in profiles:
    assert item["pointer_chase_median_ns_per_load"] > 0
    assert item["sequential_median_GB_per_s"] > 0
    assert item["sequential_bytes_per_repeat"] == report["sequential_bytes_per_repeat_target"]
print(f"Cache working-set report valid: {len(profiles)} profiles")

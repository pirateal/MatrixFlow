#!/usr/bin/env python3
import json
import sys

if len(sys.argv) != 2:
    raise SystemExit("usage: validate_fp4_lane_bench.py results.json")
with open(sys.argv[1], "r", encoding="utf-8") as stream:
    report = json.load(stream)
assert report.get("schema") == "matrixflow-fp4-lane-simd-benchmark-v1"
assert report.get("repeats") == 3
assert report.get("rate_basis") == "two independent FP4 lane additions per packed byte; not DRAM bandwidth"
backends = report.get("backends")
assert isinstance(backends, list) and len(backends) >= 1
expected = [4096, 16384, 65536, 262144, 1048576, 4194304, 16777216]
names = set()
for backend in backends:
    name = backend["backend"]
    assert name not in names, f"duplicate backend: {name}"
    names.add(name)
    profiles = backend["profiles"]
    assert [p["working_set_bytes_per_array"] for p in profiles] == expected
    for p in profiles:
        assert p["total_a_b_sum_carry_working_set_bytes"] == 4 * p["working_set_bytes_per_array"]
        assert p["passes_per_repeat"] >= 1
        assert p["sum_bytes_per_repeat"] >= p["working_set_bytes_per_array"]
        assert p["lane_adds_per_repeat"] == 2 * p["sum_bytes_per_repeat"]
        assert p["median_seconds"] > 0
        assert p["logical_lane_Gops_per_s"] > 0
        assert p["ns_per_lane_add"] > 0
assert report["selected_backend"] in names
print(f"Independent FP4 lane benchmark report valid: {len(backends)} backends x {len(expected)} working sets")

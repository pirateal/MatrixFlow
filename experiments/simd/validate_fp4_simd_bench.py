#!/usr/bin/env python3
import json
import sys

if len(sys.argv) != 2:
    raise SystemExit("usage: validate_fp4_simd_bench.py results.json")
with open(sys.argv[1], "r", encoding="utf-8") as f:
    report = json.load(f)
assert report.get("schema") == "matrixflow-fp4-simd-benchmark-v1"
assert report.get("repeats") == 3
assert report.get("rate_basis") == "logical_output_bytes_per_second; not DRAM bandwidth"
backends = report.get("backends")
assert isinstance(backends, list) and len(backends) >= 1
expected = [4096, 16384, 65536, 262144, 1048576, 4194304, 16777216]
names = set()
for backend in backends:
    name = backend["backend"]
    assert name not in names, f"duplicate backend: {name}"
    names.add(name)
    profiles = backend["profiles"]
    assert [p["working_set_bytes"] for p in profiles] == expected
    for p in profiles:
        assert p["total_a_b_out_working_set_bytes"] == 3 * p["working_set_bytes"]
        assert p["passes_per_repeat"] >= 1
        assert p["output_bytes_per_repeat"] >= p["working_set_bytes"]
        assert p["median_seconds"] > 0
        assert p["logical_output_GB_per_s"] > 0
        assert p["ns_per_output_byte"] > 0
assert report["selected_backend"] in names
print(f"FP4 SIMD performance report valid: {len(backends)} backends x {len(expected)} working sets")

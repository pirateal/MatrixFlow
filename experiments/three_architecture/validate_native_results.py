#!/usr/bin/env python3
"""Validate the native three-computer/VADD4 benchmark JSON."""
import json
import sys

if len(sys.argv) != 2:
    raise SystemExit("usage: validate_native_results.py native-results.json")
with open(sys.argv[1], "r", encoding="utf-8") as stream:
    report = json.load(stream)
assert report.get("schema") == "matrixflow-native-three-architecture-v2"
assert report.get("correctness") == "passed"
assert report.get("fp4_lane_exhaustive_pairs") == 65536
assert report.get("vadd4_vector_length") == 64
assert report.get("repeats") == 3
benchmarks = report.get("benchmarks")
assert isinstance(benchmarks, list) and len(benchmarks) == 3
assert [item.get("architecture") for item in benchmarks] == [
    "fp4", "hex", "multidimensional"
]
base_checksums = {item.get("base_state_checksum") for item in benchmarks}
vector_checksums = {item.get("vadd4_state_checksum") for item in benchmarks}
assert len(base_checksums) == 1, "base state checksum differs by representation"
assert len(vector_checksums) == 1, "VADD4 state checksum differs by representation"
assert all(item.get("median_instructions_per_second", 0) > 0 for item in benchmarks)
assert all(item.get("median_vadd4_lane_additions_per_second", 0) > 0 for item in benchmarks)
assert all(item.get("vector_backend") == report.get("selected_fp4_backend") for item in benchmarks)
assert report.get("selected_fp4_backend") in {"scalar", "avx2", "avx512", "neon", "sve"}
print("Native three-computer/VADD4 report valid: 3 architectures, matching state checksums")

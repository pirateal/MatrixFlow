#!/usr/bin/env python3
"""Validate MatrixFlow Cache Compute Engine output from one Linux runner."""
import json
import sys

EXPECTED_IDS = ["A", "B", "C", "D"]
EXPECTED_NAMES = [
    "baseline_flat",
    "cache_blocked",
    "fused_pipeline",
    "multidimensional_4d_lattice",
]
VALID_ARCHES = {"x86_64", "aarch64"}
VALID_BACKENDS = {"scalar", "avx2", "avx512", "neon", "sve"}


def main(path: str) -> None:
    with open(path, "r", encoding="utf-8") as stream:
        report = json.load(stream)

    assert report.get("schema") == "matrixflow-cache-compute-engine-v1"
    assert report.get("correctness") == "passed"
    assert report.get("architecture") in VALID_ARCHES, report.get("architecture")
    assert report.get("backend") in VALID_BACKENDS, report.get("backend")
    assert report.get("operations_per_input_byte") == 4
    assert report.get("repeats") == 3
    assert isinstance(report.get("order_seed"), int)
    assert report.get("profiles_run") == len(report.get("profiles", []))

    cache = report.get("cache", {})
    tile_plan = report.get("tile_plan", {})
    assert isinstance(cache.get("sysfs_detected"), bool)
    assert all(cache.get(key, 0) > 0 for key in (
        "l1_data_bytes", "l2_bytes", "l3_bytes", "line_bytes"
    ))
    assert all(tile_plan.get(key, 0) > 0 for key in (
        "l1_bytes_per_array", "l2_bytes_per_array", "l3_bytes_per_array"
    ))

    profiles = report.get("profiles")
    assert isinstance(profiles, list) and len(profiles) == 5
    sizes = [item.get("bytes_per_input_array") for item in profiles]
    assert sizes == [
        256 * 1024, 1 * 1024 * 1024, 4 * 1024 * 1024,
        16 * 1024 * 1024, 64 * 1024 * 1024,
    ], "expected all five staged working-set profiles"

    for profile in profiles:
        assert profile.get("aggregate_nine_array_footprint_bytes") == (
            profile["bytes_per_input_array"] * 9
        )
        order = profile.get("execution_order")
        assert isinstance(order, list) and len(order) == 4
        assert sorted(order) == EXPECTED_IDS and order[-1] == "D"
        strategies = profile.get("strategies")
        assert isinstance(strategies, list) and len(strategies) == 4
        assert [item.get("id") for item in strategies] == EXPECTED_IDS
        assert [item.get("name") for item in strategies] == EXPECTED_NAMES
        assert all(item.get("median_ms", 0) > 0 for item in strategies)
        assert all(item.get("logical_fp4_lane_gops", 0) > 0 for item in strategies)

        checksum_sets = []
        for item in strategies:
            checksums = item.get("checksums", {})
            assert set(checksums) == {"sum", "carry1", "mixed", "out", "carry2"}
            assert all(
                isinstance(value, str) and len(value) == 16
                for value in checksums.values()
            )
            checksum_sets.append(checksums)
        assert all(item == checksum_sets[0] for item in checksum_sets[1:]), (
            f"strategy checksum mismatch at {profile['bytes_per_input_array']} bytes"
        )

    print(
        "MCCE_REPORT_VALID "
        f"arch={report['architecture']} backend={report['backend']} "
        f"profiles={len(profiles)} strategies=4"
    )


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: validate_report.py mcce-results.json")
    main(sys.argv[1])

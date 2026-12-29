#!/usr/bin/env python3
"""Validate exact payload recovery and accounting in a MatrixFlow Holo report."""
from __future__ import annotations
import json
import sys
from pathlib import Path


def fail(message: str) -> None:
    raise SystemExit(f"VALIDATION FAILED: {message}")


def main() -> None:
    if len(sys.argv) != 2:
        fail("usage: validate_report.py report.json")
    try:
        report = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        fail(f"cannot read report: {exc}")

    expected = {
        "schema_version": 1, "matrix_side": 8, "logical_slots": 4096,
        "trace_features": 4096, "value_bits": 12, "trace_bytes": 98304,
    }
    for key, value in expected.items():
        if report.get(key) != value:
            fail(f"{key}: expected {value}, got {report.get(key)!r}")

    profiles = report.get("profiles")
    if not isinstance(profiles, list) or not profiles:
        fail("no benchmark profiles")
    seen = set()
    for profile in profiles:
        records = profile.get("records")
        if not isinstance(records, int) or not 1 <= records <= 4096 or records in seen:
            fail(f"invalid or duplicate record count: {records!r}")
        seen.add(records)
        if profile.get("active_logical_bytes") != records * report["page_bytes"]:
            fail(f"profile {records}: logical byte accounting mismatch")
        if profile.get("trace_bytes") != report["trace_bytes"]:
            fail(f"profile {records}: trace footprint mismatch")
        results = profile.get("results")
        if not isinstance(results, list) or {r.get("dataset") for r in results} != {"structured", "random"}:
            fail(f"profile {records}: expected structured and random datasets")
        for result in results:
            if result.get("raw_bytes") != records * report["page_bytes"]:
                fail(f"profile {records}/{result['dataset']}: raw byte accounting mismatch")
            compressed_bytes = result.get("compressed_bytes")
            if not isinstance(compressed_bytes, int) or compressed_bytes <= 0:
                fail(f"profile {records}/{result['dataset']}: invalid compressed byte count")
            if result.get("exact_payload_reads") != records or result.get("failed_reads") != 0:
                fail(f"profile {records}/{result['dataset']}: exact fallback recovery failed")
            if result.get("trace_candidate_hits", 0) + result.get("fallback_hits", 0) != records:
                fail(f"profile {records}/{result['dataset']}: lookup accounting mismatch")
            if not result.get("payload_checksum"):
                fail(f"profile {records}/{result['dataset']}: missing checksum")
            for metric in ("holographic_lookup_ns", "linear_lookup_ns", "payload_read_ns"):
                value = result.get(metric)
                if not isinstance(value, (int, float)) or value < 0:
                    fail(f"profile {records}/{result['dataset']}: invalid {metric}")
    print(f"PASS: {len(profiles)} profiles, exact compressed-page recovery, 4D trace and lookup accounting")


if __name__ == "__main__":
    main()

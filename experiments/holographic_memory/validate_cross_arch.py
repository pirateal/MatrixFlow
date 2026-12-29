#!/usr/bin/env python3
"""Verify that x86-64 and ARM64 runs agree on logical memory results."""
from __future__ import annotations
import json
import sys
from pathlib import Path


def signature(report: dict) -> tuple:
    profiles = []
    for profile in report["profiles"]:
        rows = tuple(
            (item["dataset"], item["raw_bytes"], item["payload_checksum"],
             item["trace_candidate_hits"], item["fallback_hits"],
             item["failed_reads"], item["exact_payload_reads"])
            for item in profile["results"]
        )
        profiles.append((profile["records"], rows))
    return (
        report["matrix_side"], report["logical_slots"], report["trace_features"],
        report["value_bits"], report["page_bytes"], tuple(profiles),
    )


def main() -> None:
    paths = [Path(name) for name in sys.argv[1:]]
    if len(paths) < 2:
        raise SystemExit("need at least two runner JSON reports")
    reports = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    first = signature(reports[0])
    for path, report in zip(paths[1:], reports[1:]):
        if signature(report) != first:
            raise SystemExit(f"FAIL: logical output differs in {path}")
    print(f"PASS: {len(reports)} runner reports have identical logical memory results")


if __name__ == "__main__":
    main()

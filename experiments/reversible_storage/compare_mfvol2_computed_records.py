#!/usr/bin/env python3
"""Compare deterministic MFVOL2 computed-record reports across architectures."""
from __future__ import annotations

import json
import sys
from pathlib import Path


def load(path: str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def comparable(report: dict) -> dict:
    return {
        "schema_version": report["schema_version"],
        "block_bytes": report["block_bytes"],
        "rows": report["rows"],
        "generation_history_exact": report["generation_history_exact"],
        "remount_verify": report["remount_verify"],
    }


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit("usage: compare_mfvol2_computed_records.py X64.json ARM64.json")
    x64, arm64 = map(load, sys.argv[1:])
    if x64.get("architecture") != "x86_64":
        raise SystemExit("first report is not from x86_64")
    if arm64.get("architecture") != "aarch64":
        raise SystemExit("second report is not from aarch64")
    if comparable(x64) != comparable(arm64):
        raise SystemExit("MFVOL2 computed-record semantics differ across architectures")
    print("PASS: MFVOL2 computed-record bytes, representation choices and generation history match x86_64/ARM64")


if __name__ == "__main__":
    main()

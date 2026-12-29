#!/usr/bin/env python3
"""Compare full MFVOL2 Stage 3C tiled-record integration reports."""
import json, sys
from pathlib import Path

def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))

def semantic(report):
    return {key: value for key, value in report.items() if key != "architecture"}

if len(sys.argv) != 3:
    raise SystemExit("usage: compare_mfvol2_tiled_records.py X64.json ARM64.json")
x64, arm64 = map(load, sys.argv[1:])
if x64.get("architecture") != "x86_64" or arm64.get("architecture") != "aarch64":
    raise SystemExit("architecture labels do not match x86_64 / aarch64")
for report in (x64, arm64):
    if report.get("schema_version") != 1:
        raise SystemExit("unsupported Stage 3C report schema")
    for key in ("generation_history_exact", "navigation_exact", "remount_verify", "torn_tail_recovery", "committed_corruption_rejected"):
        if report.get(key) is not True:
            raise SystemExit(f"controller invariant failed: {key}")
    for row in report.get("rows", []):
        if not row.get("exact") or row["source_sha256"] != row["reconstructed_sha256"]:
            raise SystemExit(f"non-exact reconstruction: {row.get('dataset')}")
if semantic(x64) != semantic(arm64):
    raise SystemExit("MFVOL2 tiled controller records differ across architectures")
print("PASS: complete MFVOL2 tiled records, outer framing, generations and exact recovery match x86_64/ARM64")

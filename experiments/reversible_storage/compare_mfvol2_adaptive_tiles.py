#!/usr/bin/env python3
"""Compare MFVOL2 adaptive tile reports from x86-64 and ARM64."""
import json, sys
from pathlib import Path

def load(path):
    value=json.loads(Path(path).read_text(encoding="utf-8"))
    if value.get("architecture") not in ("x86_64","aarch64"):
        raise SystemExit(f"unexpected architecture in {path}")
    return value

a,b=map(load,sys.argv[1:3])
for report in (a,b):
    if report.get("schema_version") != 1 or report.get("tile_bytes") != 4096:
        raise SystemExit("unsupported adaptive tile report schema")
    for row in report["rows"]:
        if not row.get("exact") or row["source_sha256"] != row["reconstructed_sha256"]:
            raise SystemExit(f"exact reconstruction failure: {row.get('dataset')}")
def semantic(x):
    return {k:v for k,v in x.items() if k != "architecture"}
if semantic(a) != semantic(b):
    raise SystemExit("adaptive tile decisions, sizes, tile maps or hashes differ across architectures")
print("PASS: MFVOL2 adaptive tile decisions, physical accounting and exact hashes match x86-64/ARM64")

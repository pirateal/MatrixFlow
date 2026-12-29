#!/usr/bin/env python3
import json,sys
from pathlib import Path
if len(sys.argv)!=3: raise SystemExit("usage: compare_mfvol2_wind.py X64.json ARM64.json")
a,b=[json.loads(Path(p).read_text()) for p in sys.argv[1:]]
if a.get("architecture")!="x86_64" or b.get("architecture")!="aarch64": raise SystemExit("expected x86_64 and aarch64")
def sem(x): return {k:v for k,v in x.items() if k!="architecture"}
for x in (a,b):
    for r in x["rows"]:
        if not r["exact"] or r["source_sha256"]!=r["reconstructed_sha256"]: raise SystemExit("hash or exactness failure")
if sem(a)!=sem(b): raise SystemExit("wind choices or byte counts differ across architectures")
print("PASS: single/double/triple-wind choices, exact hashes and byte counts match x86-64/ARM64")

#!/usr/bin/env python3
"""Cross-architecture comparison for Stage 4 integer neural-lattice experiment."""
import json,sys
from pathlib import Path
if len(sys.argv)!=3: raise SystemExit("usage: compare_mfvol2_neural_lattice.py X64.json ARM64.json")
a,b=[json.loads(Path(p).read_text()) for p in sys.argv[1:]]
if a.get("architecture")!="x86_64" or b.get("architecture")!="aarch64":
    raise SystemExit("expected x86_64 and aarch64 reports")
for r in (a,b):
    if r.get("schema_version")!=1 or any(not x.get("exact") or x.get("source_sha256")!=x.get("reconstructed_sha256") for x in r.get("rows",[])):
        raise SystemExit("invalid report or non-exact reconstruction")
def semantic(r): return {k:v for k,v in r.items() if k!="architecture"}
if semantic(a)!=semantic(b): raise SystemExit("neural-lattice results differ across architectures")
print("PASS: neural-lattice exact hashes, model and adaptive byte counts match x86_64/ARM64")

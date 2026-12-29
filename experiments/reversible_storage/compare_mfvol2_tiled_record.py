#!/usr/bin/env python3
"""Compare serialized MFVOL2 tile record results across native architectures."""
import json,sys
from pathlib import Path

def load(p):
    r=json.loads(Path(p).read_text(encoding="utf-8"))
    if r.get("architecture") not in ("x86_64","aarch64"):
        raise SystemExit("unexpected runner architecture")
    return r
a,b=map(load,sys.argv[1:3])
def semantic(x): return {k:v for k,v in x.items() if k!="architecture"}
if semantic(a)!=semantic(b):
    raise SystemExit("serialized tile record bytes, sizes or hashes differ")
print("PASS: serialized MFVOL2 tile record bytes, complete sizes and exact hashes match x86-64/ARM64")

#!/usr/bin/env python3
import json, sys
from pathlib import Path
p=Path(sys.argv[1] if len(sys.argv)>1 else "adaptive-array.json")
d=json.loads(p.read_text())
assert d["schema"] == "matrixflow-adaptive-array-v1"
assert d["results"], "no benchmark shapes"
for shape in d["results"]:
    rows=shape["candidates"]
    assert len(rows) >= 8, (shape["shape"], len(rows))
    checks={r["checksum"] for r in rows}
    assert len(checks)==1, f"checksum mismatch in {shape['shape']}: {checks}"
    assert all(r["median_ms"] > 0 and r["gops"] > 0 for r in rows)
    winner=min(rows,key=lambda r:r["median_ms"])
    baseline=next(r for r in rows if r["name"]=="scalar_ikj")
    print(f'{shape["shape"]:24s} {shape["m"]:3d}x{shape["n"]:<5d}x{shape["k"]:<5d} '
          f'best={winner["name"]:16s} {winner["median_ms"]:9.3f} ms '
          f'baseline={baseline["median_ms"]:9.3f} ms '
          f'speedup={baseline["median_ms"]/winner["median_ms"]:6.3f}x')
print(f'PASS: {len(d["results"])} shapes; every array matched exact INT32 output.')

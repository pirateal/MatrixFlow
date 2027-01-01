#!/usr/bin/env python3
import json, platform, sys
from pathlib import Path
d=json.loads(Path(sys.argv[1] if len(sys.argv)>1 else "q4-dot.json").read_text())
assert d["schema"]=="matrixflow-q4_0-dot-v1"
assert d["blocks"]>0 and d["elements"]==d["blocks"]*32
assert d["kernels"] and all(r["checksum"]==d["reference_checksum"] for r in d["kernels"])
assert all(r["median_ms"]>0 and r["giga_elements_s"]>0 for r in d["kernels"])
print(f'PASS: {len(d["kernels"])} kernels, {d["elements"]:,} Q4_0 x Q8_0 elements, exact dot match')
for r in d["kernels"]: print(f'{r["name"]:20s} {r["median_ms"]:10.4f} ms {r["giga_elements_s"]:9.3f} G elements/s')
print("platform:",platform.platform(),platform.machine())

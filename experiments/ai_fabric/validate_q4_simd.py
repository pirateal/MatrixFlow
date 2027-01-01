#!/usr/bin/env python3
import json, math, platform, sys
from pathlib import Path
d=json.loads(Path(sys.argv[1] if len(sys.argv)>1 else "q4-dot.json").read_text())
assert d["schema"]=="matrixflow-q4_0-scaled-dot-v2"
assert d["blocks"]>0 and d["elements"]==d["blocks"]*32
assert d["kernels"]
ref=d["reference"]
for r in d["kernels"]:
 tol=1e-5 if r["name"]=="ggml_canonical_dequant_reference" else 2e-6
 assert math.isclose(r["result"],ref,rel_tol=tol,abs_tol=1e-5), (r,ref)
 assert r["median_ms"]>0 and r["giga_elements_s"]>0
print(f'PASS: {len(d["kernels"])} scaled kernels; {d["elements"]:,} Q4_0 x Q8_0 products')
for r in d["kernels"]: print(f'{r["name"]:24s} {r["median_ms"]:10.4f} ms {r["giga_elements_s"]:9.3f} G elements/s')
print("platform:",platform.platform(),platform.machine())

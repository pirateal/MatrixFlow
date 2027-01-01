#!/usr/bin/env python3
"""Validate MatrixFlow AI fabric GEMM benchmark output."""
import json, sys
d=json.load(open(sys.argv[1],encoding="utf-8"))
assert d["schema"]=="matrixflow-ai-fabric-gemm-v1"
assert d["arithmetic"]=="signed_int8_x_int8_accumulate_int32"
assert len(d["methods"])==4
expected={"scalar_ikj","cache_blocked_32","big_pe_4x4","systolic_tile_8x8"}
for case in d["methods"]:
    assert case["n"] in (64,128,256,512)
    results=case["results"]
    assert {x["name"] for x in results}==expected
    assert len({x["checksum"] for x in results})==1, f"checksum mismatch n={case['n']}"
    assert all(x["median_ms"]>0 and x["gflops"]>0 for x in results)
print("AI fabric GEMM validation: PASS (4 architectures x 4 sizes; exact checksums)")

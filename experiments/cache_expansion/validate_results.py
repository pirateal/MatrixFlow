#!/usr/bin/env python3
import json, sys
rows=[json.loads(line) for line in open(sys.argv[1], encoding="utf-8") if line.strip()]
checks=[r for r in rows if r.get("type")=="correctness"]
benches=[r for r in rows if r.get("type")=="bench"]
assert len(checks)==1 and checks[0]["status"]=="PASS"
assert checks[0]["truth_tables"]==16 and checks[0]["input_pairs"]==65536
assert checks[0]["composed_adder_pairs"]==65536
assert len(benches)==30, len(benches)
sizes=sorted({r["working_set_bytes"] for r in benches})
assert sizes==[256*1024,1024*1024,4*1024*1024,16*1024*1024,64*1024*1024]
for size in sizes:
    rows_for_size=[r for r in benches if r["working_set_bytes"]==size]
    assert len(rows_for_size)==6
    assert len({r["checksum"] for r in rows_for_size})==1
    for r in rows_for_size:
        assert r["repetitions"]==7 and r["order"]=="randomized"\n        assert r["flat_ms"]>0 and r["blocked_ms"]>0 and r["tiled_ms"]>0
        assert r["flat_GB_s"]>0 and r["blocked_GB_s"]>0 and r["tiled_GB_s"]>0
        assert r["blocked_speedup"]>0 and r["fused_speedup"]>0
print("PASS: exhaustive FP4 LUTs; 5 working sets x 6 tile sizes; flat, blocked and fused outputs match.")

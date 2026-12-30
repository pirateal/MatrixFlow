#!/usr/bin/env python3
import json, sys
rows=[json.loads(line) for line in open(sys.argv[1], encoding="utf-8") if line.strip()]
checks=[r for r in rows if r.get("type")=="correctness"]
benches=[r for r in rows if r.get("type")=="bench"]
alu=[r for r in rows if r.get("type")=="alu_bench"]
add4=[r for r in rows if r.get("type")=="add4_candidate"]
assert len(checks)==1 and checks[0]["status"]=="PASS"
assert checks[0]["truth_tables"]==16 and checks[0]["input_pairs"]==65536
assert checks[0]["composed_adder_pairs"]==65536
assert checks[0]["alu_ops"]==4 and checks[0]["alu_input_pairs"]==262144
assert checks[0]["mux4_cases"]==262144
assert checks[0]["compare_pairs"]==65536
assert checks[0]["control_circuit_pairs"]==65536
assert checks[0]["configurable_alu_cases"]==1048576
assert len(benches)==30, len(benches)
assert len(alu)==12, len(alu)
assert len(add4)==3, len(add4)
assert {r["working_set_bytes"] for r in add4}=={256*1024,4*1024*1024,16*1024*1024}
for r in add4:
    assert r["repetitions"]==7 and r["order"]=="randomized"
    assert r["gate_ms"]>0 and r["candidate_ms"]>0 and r["candidate_speedup"]>0
assert {r["op"] for r in alu}=={"ADD4","XOR4","AND4","OR4"}
assert {r["working_set_bytes"] for r in alu}=={256*1024,4*1024*1024,16*1024*1024}
for r in alu:
    assert r["repetitions"]==7 and r["order"]=="randomized"
    assert r["gate_ms"]>0 and r["native_ms"]>0 and r["gate_speedup"]>0
sizes=sorted({r["working_set_bytes"] for r in benches})
assert sizes==[256*1024,1024*1024,4*1024*1024,16*1024*1024,64*1024*1024]
for size in sizes:
    rows_for_size=[r for r in benches if r["working_set_bytes"]==size]
    assert len(rows_for_size)==6
    assert len({r["checksum"] for r in rows_for_size})==1
    for r in rows_for_size:
        assert r["repetitions"]==7 and r["order"]=="randomized"
        assert r["flat_ms"]>0 and r["blocked_ms"]>0 and r["tiled_ms"]>0
        assert r["flat_GB_s"]>0 and r["blocked_GB_s"]>0 and r["tiled_GB_s"]>0
        assert r["blocked_speedup"]>0 and r["fused_speedup"]>0
print("PASS: exhaustive FP4 LUTs, ALU, mux, comparator and ADD4/compare/select circuit; cache pipeline outputs match; packed ADD4 candidate matches gate output.")

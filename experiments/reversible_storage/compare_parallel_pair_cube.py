import json,sys
if len(sys.argv)!=3: raise SystemExit("usage: compare_parallel_pair_cube.py X86.json ARM.json")
with open(sys.argv[1],encoding="utf-8") as f: a=json.load(f)
with open(sys.argv[2],encoding="utf-8") as f: b=json.load(f)
if a!=b: raise SystemExit("FAIL: pair-cube reports differ")
for k,v in {"requests":256,"unique_outputs":256,"logical_critical_path_layers":3,"serial_cube_reference_layers":8,"shared_transform_bytes":64,"intermediate_partial_state_bytes":32,"shared_storage_reduction":32,"all_outputs_unique":True,"all_routes_match_serial_reference":True}.items():
    if a.get(k)!=v: raise SystemExit(f"FAIL: {k}: expected {v!r}, got {a.get(k)!r}")
print("PASS: parallel pair-cube topology matches x86-64/ARM64")

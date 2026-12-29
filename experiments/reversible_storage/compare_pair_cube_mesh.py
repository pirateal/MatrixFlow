import json,sys
if len(sys.argv)!=3:raise SystemExit("usage: compare_pair_cube_mesh.py X86.json ARM.json")
a=json.load(open(sys.argv[1],encoding="utf-8"));b=json.load(open(sys.argv[2],encoding="utf-8"))
if a!=b:raise SystemExit("FAIL: 2x2 mesh reports differ")
for k,v in {"requests":256,"unique_outputs":256,"alternative_routes_per_request":2,"both_routes_exactly_equal":True,"all_routes_match_reference":True,"shared_local_partial_bytes":32,"route_specific_first_level_bytes":16}.items():
    if a.get(k)!=v:raise SystemExit(f"FAIL {k}: {a.get(k)!r}")
print("PASS: 2x2 mesh alternative routes match x86-64/ARM64")

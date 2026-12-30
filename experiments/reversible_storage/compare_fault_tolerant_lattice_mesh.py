import json
import sys

if len(sys.argv) != 3:
    raise SystemExit("usage: compare_fault_tolerant_lattice_mesh.py X86.json ARM.json")
with open(sys.argv[1], encoding="utf-8") as handle:
    x86 = json.load(handle)
with open(sys.argv[2], encoding="utf-8") as handle:
    arm = json.load(handle)
if x86 != arm:
    raise SystemExit("FAIL: fault-tolerant lattice reports differ across architectures")
required = {
    "requests": 256,
    "unique_outputs": 256,
    "available_spanning_trees": 4,
    "total_verified_scenarios": 6400,
    "all_fault_scenarios_exact": True,
    "max_standby_recomputations_per_request": 1,
    "link_hops_per_successful_route": 3,
    "shared_basis_bytes": 64,
}
for key, expected in required.items():
    if x86.get(key) != expected:
        raise SystemExit(f"FAIL: {key}: expected {expected!r}, got {x86.get(key)!r}")
print("PASS: fault-tolerant lattice route and reconstruction reports match x86-64/ARM64")

"""Cross-architecture comparator for MatrixFlow cube-routing reports."""
import json, sys

def main():
    if len(sys.argv) != 3: raise SystemExit("usage: compare_matrixflow_cube_routing.py X86.json ARM.json")
    with open(sys.argv[1], encoding="utf-8") as f: left = json.load(f)
    with open(sys.argv[2], encoding="utf-8") as f: right = json.load(f)
    if left != right:
        for key in sorted(set(left) | set(right)):
            if left.get(key) != right.get(key): print(f"{key}: x86={left.get(key)!r} arm={right.get(key)!r}")
        raise SystemExit("FAIL: cube-routing reports differ")
    expected = {"requests":256,"unique_outputs":256,"cube_count":8,
      "selector_bytes_per_request":1,"shared_transform_bytes":64,
      "shared_storage_reduction":32,"all_routes_visit_all_cubes":True,"all_outputs_unique":True}
    for key, value in expected.items():
        if left.get(key) != value: raise SystemExit(f"FAIL: {key} expected {value!r}, got {left.get(key)!r}")
    print("PASS: cube routing and exact output report match x86-64/ARM64")

if __name__ == "__main__": main()

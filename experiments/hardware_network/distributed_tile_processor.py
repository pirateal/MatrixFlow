#!/usr/bin/env python3
"""Deterministic five-node MatrixFlow distributed tile processor.

Each worker computes four output rows of C = A*B over Z16.
The assembler reconstructs C and checks it against a single-process reference.
"""
import argparse
import hashlib
import json
from pathlib import Path

N = 20
MODULUS = 16
ROWS_PER_NODE = 4
ROLES = ("a", "b", "c", "d", "e")

def matrices():
    a = [[(r * 7 + c * 3 + (r ^ c)) % MODULUS for c in range(N)] for r in range(N)]
    b = [[(r * 5 + c * 11 + (r * c)) % MODULUS for c in range(N)] for r in range(N)]
    return a, b

def dot_tile(a, b, start, stop):
    return [[sum(a[r][k] * b[k][c] for k in range(N)) % MODULUS
             for c in range(N)] for r in range(start, stop)]

def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()

def digest(obj):
    return hashlib.sha256(canonical(obj)).hexdigest()

def worker(role, out_dir):
    if role not in ROLES:
        raise SystemExit(f"unknown role: {role}")
    idx = ROLES.index(role)
    start, stop = idx * ROWS_PER_NODE, (idx + 1) * ROWS_PER_NODE
    a, b = matrices()
    tile = dot_tile(a, b, start, stop)
    record = {
        "schema": "matrixflow.distributed-tile.v1",
        "role": role, "node_index": idx, "matrix_size": N,
        "operation": "C = A*B over Z16",
        "row_start": start, "row_stop": stop,
        "tile": tile, "tile_sha256": digest(tile),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"tile-{role}.json"
    path.write_text(json.dumps(record, indent=2) + "\n")
    print(f"TILE_READY role={role} rows={start}:{stop} sha256={record['tile_sha256']}")
    
def assemble(tiles_dir, out_path):
    records = {}
    for path in sorted(tiles_dir.rglob("tile-*.json")):
        record = json.loads(path.read_text())
        role = record["role"]
        if role in records:
            raise SystemExit(f"duplicate tile from role {role}")
        if record["schema"] != "matrixflow.distributed-tile.v1":
            raise SystemExit(f"bad schema in {path}")
        if digest(record["tile"]) != record["tile_sha256"]:
            raise SystemExit(f"tile digest mismatch for role {role}")
        records[role] = record
    if set(records) != set(ROLES):
        raise SystemExit(f"missing workers: expected {ROLES}, got {sorted(records)}")
    result = [[None] * N for _ in range(N)]
    covered = []
    for role in ROLES:
        rec = records[role]
        start, stop = rec["row_start"], rec["row_stop"]
        if stop - start != ROWS_PER_NODE or len(rec["tile"]) != ROWS_PER_NODE:
            raise SystemExit(f"invalid tile shape from {role}")
        for offset, row in enumerate(rec["tile"]):
            if len(row) != N:
                raise SystemExit(f"invalid row width from {role}")
            result[start + offset] = row
            covered.append(start + offset)
    if sorted(covered) != list(range(N)):
        raise SystemExit("row coverage is incomplete or overlapping")
    a, b = matrices()
    reference = dot_tile(a, b, 0, N)
    mismatches = [(r, c, result[r][c], reference[r][c])
                  for r in range(N) for c in range(N)
                  if result[r][c] != reference[r][c]]
    if mismatches:
        raise SystemExit(f"reference mismatch count={len(mismatches)} first={mismatches[0]}")
    report = {
        "schema": "matrixflow.distributed-tile-result.v1",
        "nodes_expected": len(ROLES), "nodes_received": len(records),
        "matrix_size": N, "operation": "C = A*B over Z16",
        "output_elements": N*N, "verified_elements": N*N,
        "reference_mismatches": 0, "row_coverage": sorted(covered),
        "worker_tile_sha256": {role: records[role]["tile_sha256"] for role in ROLES},
        "result_sha256": digest(result),
        "transport": "GitHub Actions artifacts (store-and-forward; not live TCP)",
        "result": result,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"DISTRIBUTED_MATRIX_PASS nodes={len(records)} elements={N*N} mismatches=0 sha256={report['result_sha256']}")

def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("worker", "assemble"))
    p.add_argument("--role")
    p.add_argument("--out-dir", type=Path, default=Path("tile-out"))
    p.add_argument("--tiles-dir", type=Path, default=Path("tiles"))
    p.add_argument("--report", type=Path, default=Path("distributed-result/report.json"))
    args = p.parse_args()
    if args.mode == "worker":
        if not args.role:
            p.error("--role is required in worker mode")
        worker(args.role, args.out_dir)
    else:
        assemble(args.tiles_dir, args.report)

if __name__ == "__main__":
    main()

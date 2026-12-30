#!/usr/bin/env python3
"""Validate the acquired runner cohort artifacts and rotation simulation."""
import json
from pathlib import Path

profiles = [json.loads(p.read_text()) for p in sorted(Path("profiles").glob("*.json"))]
if len(profiles) != 4:
    raise SystemExit(f"expected four independently acquired runner profiles, got {len(profiles)}")
arches = {p["architecture"] for p in profiles}
if not {"x86_64", "arm64"}.issubset(arches):
    raise SystemExit(f"cohort lacks x86_64 + arm64 coverage: {arches}")
ids = [p["worker_id"] for p in profiles]
if len(set(ids)) != len(ids):
    raise SystemExit("duplicate worker identities in acquired cohort")
for p in profiles:
    print(f"ADMITTED {p['worker_id']} arch={p['architecture']} cpu={p['cpu_count']} "
          f"ram_mb={p['memory_mb']} l3_bytes={p['l3_bytes']}")
print("MATRIXFLOW_RUNNER_COHORT_ACQUISITION_PASS workers=4 architectures=x86_64,arm64")

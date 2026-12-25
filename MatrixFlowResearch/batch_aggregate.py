"""Validate and summarize one complete MatrixFlow CPU batch campaign."""
from __future__ import annotations

import json
import sys
from pathlib import Path

EXPECTED_FAMILIES = {"lattice", "fp4_logic", "nonlinear_tensor", "feedback"}
EXPECTED_BATCH_IDS = {0, 1, 2, 3}


def main():
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "combined-batches")
    reports = [json.loads(path.read_text(encoding="utf-8")) for path in sorted(root.glob("*.json"))]
    expected = {(family, batch_id) for family in EXPECTED_FAMILIES for batch_id in EXPECTED_BATCH_IDS}
    actual = {(r.get("family"), r.get("batch_id")) for r in reports}
    if actual != expected:
        raise SystemExit(
            f"batch coverage mismatch: missing={sorted(expected - actual)}, extra={sorted(actual - expected)}"
        )
    failed = [r for r in reports if r.get("status") != "passed" or r.get("exact") is not True]
    if failed:
        raise SystemExit(f"failed or inexact batches: {[(r.get('family'), r.get('batch_id')) for r in failed]}")
    logic_pairs = sum(int(r.get("input_pairs", 0)) for r in reports if r.get("family") == "fp4_logic")
    if logic_pairs != 256:
        raise SystemExit(f"FP4 logic campaign did not cover all 256 input pairs: {logic_pairs}")
    summary = {
        "campaign": "matrixflow-cpu-batch-research",
        "status": "passed",
        "batch_count": len(reports),
        "families": sorted(EXPECTED_FAMILIES),
        "total_cases": sum(int(r["cases"]) for r in reports),
        "total_elapsed_worker_seconds": round(sum(float(r["elapsed_seconds"]) for r in reports), 6),
        "reports": reports,
        "interpretation": "CPU software-reference validation only; no hardware speedup is inferred.",
    }
    (root / "cpu-batch-summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "reports"}, indent=2))


if __name__ == "__main__":
    main()

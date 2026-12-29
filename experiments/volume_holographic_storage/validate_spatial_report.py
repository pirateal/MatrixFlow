#!/usr/bin/env python3
"""Validate one spatial holographic channel report."""
from __future__ import annotations
import json
import sys
from pathlib import Path

def main() -> int:
    report = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    assert report["schema"] == "matrixflow-spatial-volume-hologram-v1"
    assert report["matrixflow_fp4_controller"]["result"] == "PASS"
    rows = {row["page_count"]: row for row in report["mild_capacity_sweep"]}
    for count in (1, 8, 16, 32, 64, 65):
        assert count in rows
        row = rows[count]
        assert row["page_count"] == count
        assert row["exact_pages"] + row["failed_pages"] == count
        assert row["code_collisions"] == (1 if count == 65 else 0)
    assert rows[1]["exact_pages"] == 1, rows[1]
    assert rows[16]["exact_pages"] >= 15, rows[16]
    assert rows[16]["failed_pages"] <= 1, rows[16]
    assert rows[65]["failed_pages"] >= 1, rows[65]
    challenge = report["challenge_profile"]
    assert challenge["page_count"] == 16
    assert challenge["exact_pages"] + challenge["failed_pages"] == 16
    print(f"PASS: {Path(sys.argv[1]).name}; spatial page registration/equalization report validated")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())

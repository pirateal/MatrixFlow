#!/usr/bin/env python3
"""Validate the structure and integrity claims in one holographic-channel report."""
from __future__ import annotations
import json
import sys
from pathlib import Path

def main() -> int:
    path = Path(sys.argv[1])
    report = json.loads(path.read_text(encoding="utf-8"))
    assert report["schema"] == "matrixflow-virtual-volume-hologram-v1"
    assert report["matrixflow_fp4_controller"]["result"] == "PASS"
    assert report["ecc_fault_injection"]["result"] == "PASS"
    sweep = report["capacity_sweep"]
    by_count = {entry["page_count"]: entry for entry in sweep}
    for count in (1, 4, 8, 16, 32, 64):
        assert count in by_count
        row = by_count[count]
        assert row["exact_pages"] == count, (count, row)
        assert row["code_collisions"] == 0, (count, row)
        assert row["object_sha256_match"], (count, row)
    over = by_count[65]
    assert over["code_collisions"] == 1, over
    assert over["failed_pages"] >= 1, over
    calibration = report["reference_calibration"]
    assert calibration["calibrated_exact_pages"] == calibration["tested_pages"], calibration
    print(f"PASS: {path.name}; exact pages through 64 codes; over-capacity alias detected; read-head calibration and FP4/ECC checks passed")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())

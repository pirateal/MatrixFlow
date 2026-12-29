#!/usr/bin/env python3
"""Compare deterministic content and outcomes across x86-64 and ARM64 reports."""
from __future__ import annotations
import json
import sys
from pathlib import Path

def main() -> int:
    left = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    right = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
    assert left["schema"] == right["schema"]
    assert left["configuration"] == right["configuration"]
    for a, b in zip(left["capacity_sweep"], right["capacity_sweep"], strict=True):
        for key in (
            "page_count", "reference_code_capacity", "code_collisions",
            "exact_pages", "failed_pages", "source_payload_bytes",
            "virtual_volume_bytes", "raw_coded_bit_errors",
            "corrected_codewords", "uncorrectable_codewords",
            "source_sha256", "recovered_sha256", "object_sha256_match",
        ):
            assert a[key] == b[key], (a["page_count"], key, a[key], b[key])
    for key in ("calibrated_exact_pages", "uncalibrated_exact_pages", "tested_pages"):
        assert left["reference_calibration"][key] == right["reference_calibration"][key]
    for a, b in zip(left["reference_calibration"]["rows"], right["reference_calibration"]["rows"], strict=True):
        for key in ("page_id", "calibrated_checksum_ok", "uncalibrated_checksum_ok",
                    "uncalibrated_raw_bit_errors", "calibrated_raw_bit_errors",
                    "corrected_codewords", "uncorrectable_codewords"):
            assert a[key] == b[key], (key, a[key], b[key])
    for key in ("transition_image_sha256", "transition_image_bytes",
                "addresses_round_tripped", "fp4_symbol_pairs_checked"):
        assert left["matrixflow_fp4_controller"][key] == right["matrixflow_fp4_controller"][key]
    assert left["ecc_fault_injection"] == right["ecc_fault_injection"]
    print("PASS: x86-64 and ARM64 produced identical page hashes, recovery outcomes, ECC results and MatrixFlow FP4 controller signatures")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())

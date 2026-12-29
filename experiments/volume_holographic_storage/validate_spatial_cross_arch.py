#!/usr/bin/env python3
"""Compare spatial channel logical results across x86-64 and ARM64."""
from __future__ import annotations
import json
import sys
from pathlib import Path

def main() -> int:
    left = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    right = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
    assert left["schema"] == right["schema"]
    assert left["configuration"] == right["configuration"]
    for left_rows, right_rows, label in (
        (left["mild_capacity_sweep"], right["mild_capacity_sweep"], "mild"),
        ([left["challenge_profile"]], [right["challenge_profile"]], "challenge"),
    ):
        assert len(left_rows) == len(right_rows)
        for a, b in zip(left_rows, right_rows, strict=True):
            for key in (
                "page_count", "severity", "noise_sigma", "exact_pages",
                "failed_pages", "code_collisions", "raw_bit_errors",
                "corrected_codewords", "uncorrectable_codewords",
                "source_payload_bytes", "source_sha256", "recovered_sha256",
                "object_sha256_match", "volume_array_bytes",
                "clipped_component_fraction", "quantization_step",
            ):
                assert a[key] == b[key], (label, key, a[key], b[key])
    for key in ("transition_image_sha256", "transition_image_bytes",
                "addresses_round_tripped", "fp4_symbol_pairs_checked"):
        assert left["matrixflow_fp4_controller"][key] == right["matrixflow_fp4_controller"][key]
    print("PASS: x86-64 and ARM64 spatial page recovery, distortion outcomes and MatrixFlow FP4 signatures are identical")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Compare logical density and exact-file outcomes across x86-64 and ARM64."""
from __future__ import annotations

import json
import sys
from pathlib import Path

KEYS = (
    "mode",
    "bits_per_symbol",
    "constellation_points",
    "payload_bytes_per_page",
    "page_count",
    "source_file_bytes",
    "reconstructed_file_bytes",
    "source_sha256",
    "reconstructed_sha256",
    "file_exact",
    "exact_pages",
    "failed_pages",
    "raw_bit_errors",
    "corrected_codewords",
    "uncorrectable_codewords",
    "code_collisions",
    "detector_pixels_per_page",
    "logical_symbol_cells_per_page",
    "pilot_cells_per_page",
    "data_cells_per_page",
    "total_used_cells_per_page",
    "cell_occupancy_fraction",
    "coded_bits_per_detector_pixel",
    "payload_bits_per_detector_pixel",
    "payload_bits_per_data_cell",
    "relative_payload_density_vs_bpsk",
    "volume_array_bytes",
    "clipped_component_fraction",
    "quantization_step",
)


def main() -> int:
    if len(sys.argv) != 3:
        raise SystemExit("usage: validate_density_cross_arch.py X64.json ARM64.json")
    x64 = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    arm64 = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
    assert x64["schema"] == arm64["schema"]
    assert x64["source_sha256"] == arm64["source_sha256"]
    assert x64["configuration"] == arm64["configuration"]
    assert len(x64["modes"]) == len(arm64["modes"]) == 3
    for left, right in zip(x64["modes"], arm64["modes"]):
        for key in KEYS:
            assert left[key] == right[key], (left["mode"], key, left[key], right[key])
        left_pages = left["page_diagnostics"]
        right_pages = right["page_diagnostics"]
        assert len(left_pages) == len(right_pages), left["mode"]
        for a, b in zip(left_pages, right_pages, strict=True):
            for key in ("page_id", "checksum_ok", "raw_bit_errors"):
                assert a[key] == b[key], (left["mode"], key, a[key], b[key])
    print("x86-64 and ARM64 density reports agree on all logical and file-reconstruction results.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

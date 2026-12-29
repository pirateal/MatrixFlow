#!/usr/bin/env python3
"""Validate measured density sweep outputs without hiding failed reconstructions."""
from __future__ import annotations

import json
import sys
from pathlib import Path

EXPECTED = {
    1: ("BPSK-1bit", 30),
    2: ("QPSK-2bit", 15),
    3: ("8PSK-3bit", 10),
}


def main() -> int:
    if len(sys.argv) != 2:
        raise SystemExit("usage: validate_density_report.py REPORT.json")
    path = Path(sys.argv[1])
    report = json.loads(path.read_text(encoding="utf-8"))
    assert report["schema"] == "matrixflow-holographic-density-sweep-v1"
    assert report["configuration"]["page_dimensions"] == [160, 160]
    assert report["configuration"]["symbol_cell_pixels"] == [2, 2]
    assert report["configuration"]["fixed_volume_depth"] == 64
    assert report["configuration"]["source_file_bytes"] == 7680
    assert len(report["modes"]) == 3
    assert report["source_sha256"]

    for item in report["modes"]:
        bits = int(item["bits_per_symbol"])
        expected_name, expected_pages = EXPECTED[bits]
        assert item["mode"] == expected_name
        assert item["page_count"] == expected_pages
        assert item["source_file_bytes"] == 7680
        assert item["reconstructed_file_bytes"] == 7680
        assert item["source_sha256"] == report["source_sha256"]
        assert item["code_collisions"] == 0
        assert item["exact_pages"] + item["failed_pages"] == expected_pages
        assert item["data_cells_per_page"] == 3328
        assert item["pilot_cells_per_page"] == 128
        assert item["total_used_cells_per_page"] == 3456
        assert abs(item["relative_payload_density_vs_bpsk"] - bits) < 1e-12
        assert abs(item["payload_bits_per_detector_pixel"] - (0.08 * bits)) < 1e-9
        assert bool(item["file_exact"]) == (
            item["source_sha256"] == item["reconstructed_sha256"]
        )
        reconstructed_path = path.parent / item["reconstructed_file"]
        assert reconstructed_path.exists()
        assert reconstructed_path.stat().st_size == 7680
        print(
            f"{expected_name}: {item['exact_pages']}/{expected_pages} exact pages; "
            f"file_exact={item['file_exact']}; "
            f"raw_errors={item['raw_bit_errors']}; "
            f"corrected={item['corrected_codewords']}; "
            f"uncorrectable={item['uncorrectable_codewords']}; "
            f"density={bits}x; write={item['write_ms']:.2f} ms; "
            f"read={item['read_ms']:.2f} ms"
        )
    print("Density report structure and reconstruction artifacts validated.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

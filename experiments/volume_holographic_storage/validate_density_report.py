#!/usr/bin/env python3
"""Validate density, full-depth capacity and 8-PSK noise-sweep artifacts."""
from __future__ import annotations

import json
import sys
from pathlib import Path

EXPECTED = {
    1: ("BPSK-1bit", 30),
    2: ("QPSK-2bit", 15),
    3: ("8PSK-3bit", 10),
}
NOISE_POINTS = (0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30)


def validate_mode(item: dict, bits: int, pages: int, file_bytes: int,
                  directory: Path, source_path: str | None = None) -> None:
    expected_name = EXPECTED[bits][0]
    assert item["mode"] == expected_name
    assert item["bits_per_symbol"] == bits
    assert item["page_count"] == pages
    assert item["source_file_bytes"] == file_bytes
    assert item["reconstructed_file_bytes"] == file_bytes
    assert item["code_collisions"] == 0
    assert item["exact_pages"] + item["failed_pages"] == pages
    assert item["data_cells_per_page"] == 3328
    assert item["pilot_cells_per_page"] == 128
    assert item["total_used_cells_per_page"] == 3456
    assert abs(item["relative_payload_density_vs_bpsk"] - bits) < 1e-12
    assert abs(item["payload_bits_per_detector_pixel"] - (0.08 * bits)) < 1e-9
    assert bool(item["file_exact"]) == (
        item["source_sha256"] == item["reconstructed_sha256"]
    )
    reconstructed_path = directory / item["reconstructed_file"]
    assert reconstructed_path.exists()
    assert reconstructed_path.stat().st_size == file_bytes
    if source_path:
        source = directory / source_path
        assert source.exists() and source.stat().st_size == file_bytes
        assert __import__("hashlib").sha256(source.read_bytes()).hexdigest() == item["source_sha256"]


def main() -> int:
    if len(sys.argv) != 2:
        raise SystemExit("usage: validate_density_report.py REPORT.json")
    path = Path(sys.argv[1])
    report = json.loads(path.read_text(encoding="utf-8"))
    assert report["schema"] == "matrixflow-holographic-density-sweep-v1"
    config = report["configuration"]
    assert config["page_dimensions"] == [160, 160]
    assert config["symbol_cell_pixels"] == [2, 2]
    depth = int(config["fixed_volume_depth"])
    assert depth == 64
    assert config["source_file_bytes"] == 7680
    assert len(report["modes"]) == 3
    assert report["source_sha256"]

    for item in report["modes"]:
        bits = int(item["bits_per_symbol"])
        expected_name, expected_pages = EXPECTED[bits]
        validate_mode(item, bits, expected_pages, 7680, path.parent)
        print(
            f"{expected_name}: {item['exact_pages']}/{expected_pages} exact pages; "
            f"file_exact={item['file_exact']}; raw_errors={item['raw_bit_errors']}; "
            f"corrected={item['corrected_codewords']}; "
            f"uncorrectable={item['uncorrectable_codewords']}; "
            f"density={bits}x; write={item['write_ms']:.2f} ms; "
            f"read={item['read_ms']:.2f} ms"
        )

    capacity = report["full_depth_capacity_sweep"]
    assert len(capacity) == 3
    for item in capacity:
        bits = int(item["bits_per_symbol"])
        file_bytes = depth * 256 * bits
        validate_mode(item, bits, depth, file_bytes, path.parent, item["source_file"])
        print(
            f"FULL VOLUME {item['mode']}: {file_bytes} bytes / {depth} pages; "
            f"{item['exact_pages']}/{depth} exact; file_exact={item['file_exact']}"
        )

    noise = report["8psk_noise_robustness_sweep"]
    if config["spatial_profile"] == "mild":
        assert len(noise) == len(NOISE_POINTS)
        for item, sigma in zip(noise, NOISE_POINTS, strict=True):
            assert item["bits_per_symbol"] == 3
            assert item["noise_sigma"] == sigma
            validate_mode(item, 3, 10, 7680, path.parent)
            print(
                f"8PSK noise sigma {sigma:.2f}: {item['exact_pages']}/10 exact; "
                f"errors={item['raw_bit_errors']}; uncorrectable={item['uncorrectable_codewords']}"
            )
    else:
        assert noise == []

    print("Density, capacity and noise reports and reconstruction artifacts validated.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Compare model outputs from x86-64 and ARM64 runners."""
from __future__ import annotations
import json
import sys
from pathlib import Path


def signature(report: dict) -> tuple:
    m = report["mandelbrot_8k"]
    image = report["real_image_inverse_fractal"]
    ifs = image["ifs"]
    return (
        m["width"], m["height"], m["raw_grayscale_bytes"],
        m["pixel_sha256"], m["reconstructed_sha256"],
        image["source_file_sha256"], image["working_dimensions"],
        image["working_pixel_sha256"], ifs["model_bytes"],
        ifs["model_sha256"], ifs["lossy_reconstruction_sha256"],
        ifs["exact_roundtrip"], ifs["exact_reconstruction_sha256"],
        ifs["residual_compressed_bytes"], ifs["exact_bundle_bytes"],
    )


def main() -> None:
    paths = [Path(value) for value in sys.argv[1:]]
    if len(paths) < 2:
        raise SystemExit("need at least two runner reports")
    reports = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    first = signature(reports[0])
    for path, report in zip(paths[1:], reports[1:]):
        if signature(report) != first:
            raise SystemExit(f"FAIL: deterministic model output differs in {path}")
    print(f"PASS: {len(reports)} architecture reports match on algorithm and IFS payload hashes")


if __name__ == "__main__":
    main()

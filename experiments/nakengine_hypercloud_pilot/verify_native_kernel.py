#!/usr/bin/env python3
"""Compare the compiled native tile kernel against the Python reference."""
from __future__ import annotations
import json
from native_kernel import mandelbrot_tile_native
from worker import mandelbrot_tile

cases = [
    {"full_width": 1024, "full_height": 1024, "x0": 0, "y0": 0,
     "width": 64, "height": 64, "max_iter": 80},
    {"full_width": 1024, "full_height": 1024, "x0": 512, "y0": 512,
     "width": 64, "height": 64, "max_iter": 80},
    {"full_width": 1024, "full_height": 1024, "x0": 960, "y0": 960,
     "width": 64, "height": 64, "max_iter": 80},
    {"full_width": 320, "full_height": 240, "x0": 96, "y0": 72,
     "width": 64, "height": 64, "max_iter": 100},
]
records = []
for index, payload in enumerate(cases):
    expected = mandelbrot_tile(payload)
    actual = mandelbrot_tile_native(payload)
    for field in ("width", "height", "pixels", "pixel_iterations", "sha256"):
        if actual[field] != expected[field]:
            raise AssertionError(
                f"case {index}: {field} mismatch: {actual[field]} != {expected[field]}"
            )
    records.append({"case": index, "pixels": actual["pixels"],
                    "pixel_iterations": actual["pixel_iterations"],
                    "sha256": actual["sha256"], "backend": actual["backend"]})
print("NAKENGINE_NATIVE_KERNEL_EQUIVALENCE_PASS", json.dumps(records, sort_keys=True))

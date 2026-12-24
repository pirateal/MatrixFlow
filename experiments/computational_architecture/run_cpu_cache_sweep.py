#!/usr/bin/env python3
"""Run a modest multi-size native CPU cache/SIMD sweep on a CI runner."""
from __future__ import annotations
import json
import pathlib
import subprocess
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent
SOURCE = ROOT / "cpu_cache_kernel.cpp"


def main():
    with tempfile.TemporaryDirectory() as tmp:
        binary = pathlib.Path(tmp) / "cpu_cache_kernel"
        subprocess.run(
            ["c++", "-O3", "-std=c++17", "-Wall", "-Wextra", "-pedantic",
             str(SOURCE), "-o", str(binary)],
            check=True,
        )
        sweep = []
        for n in (128, 256, 384):
            raw = subprocess.check_output(
                [str(binary), "--n", str(n), "--repeats", "5"], text=True
            )
            result = json.loads(raw)
            sweep.append(result)
        print(json.dumps({"purpose": "exploratory timing; not a portable speed claim",
                          "runs": sweep}, indent=2))


if __name__ == "__main__":
    main()

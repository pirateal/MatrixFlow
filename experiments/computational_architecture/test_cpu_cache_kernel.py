#!/usr/bin/env python3
"""Compile and validate native MatrixFlow cache kernels; timing is smoke-only."""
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
        cmd = ["c++", "-O3", "-std=c++17", "-Wall", "-Wextra", "-pedantic",
               str(SOURCE), "-o", str(binary)]
        subprocess.run(cmd, check=True)
        output = subprocess.check_output([str(binary), "--smoke"], text=True)
        result = json.loads(output)
        assert result["n"] == 96
        assert result["l2_bytes"] > 0
        assert result["warmup"] is True
        assert result["results"]
        for row in result["results"]:
            assert row["scalar_blocked_error"] < 2e-3, row
            assert row["avx2_blocked_error"] < 2e-3, row
            assert row["reference_ms"] > 0
            assert row["scalar_blocked_ms"] > 0
            assert row["avx2_blocked_ms"] > 0
            assert row["tiling_speedup"] > 0
            assert row["tiling_plus_simd_speedup"] > 0
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

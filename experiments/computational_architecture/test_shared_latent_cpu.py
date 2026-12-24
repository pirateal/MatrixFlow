#!/usr/bin/env python3
"""Compile and verify the native shared-latent CPU projection."""
from __future__ import annotations
import json
import pathlib
import subprocess
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent
SOURCE = ROOT / "shared_latent_cpu.cpp"


def main():
    with tempfile.TemporaryDirectory() as tmp:
        binary = pathlib.Path(tmp) / "shared_latent_cpu"
        subprocess.run(
            ["c++", "-O3", "-std=c++17", "-Wall", "-Wextra", "-pedantic",
             str(SOURCE), "-o", str(binary)],
            check=True,
        )
        result = json.loads(subprocess.check_output([str(binary), "--smoke"], text=True))
        assert result["max_abs_error"] < 2e-3, result
        assert result["shared_latent_macs"] < result["dense_macs"], result
        assert result["factor_bytes"] < result["dense_weight_bytes"], result
        assert result["dense_ms"] > 0 and result["shared_latent_ms"] > 0
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

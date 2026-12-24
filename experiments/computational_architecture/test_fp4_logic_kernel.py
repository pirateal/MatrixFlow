#!/usr/bin/env python3
"""Compile and check packed 4-bit logic against byte-per-symbol reference."""
from __future__ import annotations
import json
import pathlib
import subprocess
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent
SOURCE = ROOT / "fp4_logic_kernel.cpp"


def main():
    with tempfile.TemporaryDirectory() as tmp:
        binary = pathlib.Path(tmp) / "fp4_logic_kernel"
        subprocess.run(
            ["c++", "-O3", "-std=c++17", "-Wall", "-Wextra", "-pedantic",
             str(SOURCE), "-o", str(binary)],
            check=True,
        )
        result = json.loads(subprocess.check_output([str(binary), "--smoke"], text=True))
        assert result["nodes"] == 4096
        assert result["packed_bytes"] * 2 == result["unpacked_bytes"]
        assert len(result["results"]) == 5
        for row in result["results"]:
            assert row["exact_match"] is True
            assert row["byte_ms"] > 0 and row["packed_ms"] > 0
            assert row["storage_reduction"] == 2.0
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Compare shared-latent projection at several batch sizes."""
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
        runs = []
        for batch in (1, 16, 64):
            raw = subprocess.check_output(
                [str(binary), "--batch", str(batch), "--repeats", "7"],
                text=True,
            )
            runs.append(json.loads(raw))
        print(json.dumps({
            "purpose": "structured shared-basis benchmark; weights materialised before timing",
            "runs": runs,
        }, indent=2))


if __name__ == "__main__":
    main()

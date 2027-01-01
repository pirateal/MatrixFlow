#!/usr/bin/env python3
"""Compile, execute and validate the native C11 cache-compute benchmark."""
from __future__ import annotations

import pathlib
import re
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[2]
SOURCE = ROOT / "experiments/hardware_pool/native_cache_compute.c"


def run(command: list[str]) -> str:
    result = subprocess.run(command, cwd=ROOT, text=True, capture_output=True)
    if result.returncode:
        sys.stderr.write(result.stdout)
        sys.stderr.write(result.stderr)
        raise SystemExit(result.returncode)
    return result.stdout


def main() -> int:
    cc = ["cc", "-std=c11", "-O3", "-Wall", "-Wextra", "-Werror", str(SOURCE), "-o"]
    with tempfile.TemporaryDirectory(prefix="matrixflow-c11-") as temp:
        binary = str(pathlib.Path(temp) / "native_cache_compute")
        run(cc + [binary])
        self_test = run([binary, "--self-test"])
        if "SELF_TEST=PASS" not in self_test:
            raise SystemExit("native C11 self-test did not pass")
        output = run([binary, "--quick"])
        results = [line for line in output.splitlines() if line.startswith("RESULT ")]
        traversals = [line for line in output.splitlines() if line.startswith("TRAVERSAL ")]
        if len(results) != 6 or len(traversals) != 6:
            raise SystemExit(f"unexpected benchmark result counts: results={len(results)} traversals={len(traversals)}")
        if any("verified=yes" not in line for line in results + traversals):
            raise SystemExit("one or more benchmark result checks failed")
        if not re.search(r"HOST .*machine=", output):
            raise SystemExit("host architecture inventory missing")
        print(self_test.strip())
        print(output, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

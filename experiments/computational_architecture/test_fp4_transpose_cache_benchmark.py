#!/usr/bin/env python3
"""Compile and validate Pass36 AVX2 nibble packing and SWAR plane decoding."""
import pathlib
import re
import subprocess
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent
SOURCE = ROOT / "fp4_transpose_cache_benchmark.cpp"

def main() -> None:
    with tempfile.TemporaryDirectory(prefix="matrixflow-pass36-") as td:
        exe = pathlib.Path(td) / "pass36"
        build = subprocess.run(
            ["c++", "-O3", "-std=c++17", "-mavx2", "-fno-tree-vectorize",
             "-fno-tree-slp-vectorize", str(SOURCE), "-o", str(exe)],
            capture_output=True, text=True, check=False)
        if build.returncode:
            raise RuntimeError("Pass36 compile failed:\n" + build.stdout + build.stderr)
        result = subprocess.run(
            [str(exe), "--smoke", "--rounds", "2", "--repeats", "3"],
            capture_output=True, text=True, check=False, timeout=60)
        if result.returncode:
            raise RuntimeError("Pass36 run failed:\n" + result.stdout + result.stderr)
        if "PASS36_TAIL_TEST_OK cases=7" not in result.stdout:
            raise AssertionError("Partial-block tail tests did not run")
        rows = [line for line in result.stdout.splitlines() if line.startswith("PASS36_RESULT ")]
        if len(rows) != 7:
            raise AssertionError(f"Expected seven smoke rows, found {len(rows)}")
        for line in rows:
            if "exact_match=true" not in line:
                raise AssertionError("Exactness flag missing: " + line)
            for key in ("scalar_pack_ms=", "avx2_pack_ms=", "scalar_unpack_ms=",
                        "swar_unpack_ms=", "avx2_byte_ms=", "scalar_convert_e2e_ms=",
                        "fast_convert_e2e_ms="):
                if not re.search(re.escape(key) + r"[0-9]+\.[0-9]+", line):
                    raise AssertionError("Missing timing " + key + ": " + line)
        print("PASS36_TEST_OK rows=7 pack_and_unpack_exact=true")
        print(result.stdout)

if __name__ == "__main__":
    main()

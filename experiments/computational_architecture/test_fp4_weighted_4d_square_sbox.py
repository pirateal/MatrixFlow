#!/usr/bin/env python3
"""Compile and verify Pass43's specialized GF(16) squaring S-box."""
import json
import pathlib
import subprocess
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent
SOURCE = ROOT / "fp4_weighted_4d_square_sbox.cpp"


def run_case(exe, args, side, iterations):
    run = subprocess.run(
        [str(exe), *args],
        capture_output=True,
        text=True,
        check=False,
        timeout=180,
    )
    if run.returncode:
        raise RuntimeError("Pass43 execution failed:\n" + run.stdout + run.stderr)
    line = next((value for value in run.stdout.splitlines() if value.startswith("{")), None)
    if not line:
        raise AssertionError("Pass43 JSON result missing:\n" + run.stdout)
    result = json.loads(line)
    assert result["topology"] == "heterogeneous_weighted_4d_torus"
    assert result["tiles_per_axis"] == side
    assert result["nodes"] == side ** 4 * 64
    assert result["iterations"] == iterations
    assert result["exact_match"] is True
    assert result["extra_topology_bytes"] == 0
    assert result["current_sbox_ms"] > 0
    assert result["linear_square_sbox_ms"] > 0
    assert result["current_over_linear_square_sbox"] > 0
    assert result["checksum"] != 0
    return result


def main():
    with tempfile.TemporaryDirectory(prefix="matrixflow-pass43-") as td:
        exe = pathlib.Path(td) / "pass43"
        build = subprocess.run(
            [
                "c++", "-O3", "-std=c++17", "-fno-tree-vectorize",
                "-fno-tree-slp-vectorize", "-Wall", "-Wextra",
                "-Wno-return-type", "-pedantic", str(SOURCE), "-o", str(exe),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if build.returncode:
            raise RuntimeError("Pass43 compile failed:\n" + build.stdout + build.stderr)

        smoke = run_case(exe, ["--smoke"], 2, 2)
        side3 = run_case(
            exe, ["--tiles", "3", "--iterations", "3", "--repeats", "3"], 3, 3
        )
        print("PASS43_TEST_OK sbox_patterns=16 random_planes=128 full_lattice_exact=true")
        print(json.dumps({"smoke": smoke, "side3": side3}, indent=2))


if __name__ == "__main__":
    main()

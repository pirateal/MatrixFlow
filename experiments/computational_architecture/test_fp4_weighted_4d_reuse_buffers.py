#!/usr/bin/env python3
"""Compile and verify Pass39's allocation-reuse weighted 4D kernel."""
import json
import pathlib
import subprocess
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent
SOURCE = ROOT / "fp4_weighted_4d_reuse_buffers.cpp"


def run_case(exe, args, expected_side, expected_iterations):
    run = subprocess.run(
        [str(exe), *args],
        capture_output=True,
        text=True,
        check=False,
        timeout=180,
    )
    if run.returncode:
        raise RuntimeError("Pass39 execution failed:\n" + run.stdout + run.stderr)
    result_line = next((line for line in run.stdout.splitlines() if line.startswith("{")), None)
    if not result_line:
        raise AssertionError("Pass39 JSON result missing:\n" + run.stdout)
    result = json.loads(result_line)
    assert result["topology"] == "heterogeneous_weighted_4d_torus"
    assert result["tiles_per_axis"] == expected_side
    assert result["iterations"] == expected_iterations
    assert result["nodes"] == expected_side ** 4 * 64
    assert result["exact_match"] is True
    assert result["baseline_vector_allocations_per_call"] == expected_iterations + 1
    assert result["reused_vector_allocations_per_call"] == 2
    assert result["additional_topology_bytes"] == 0
    assert result["baseline_ms"] > 0
    assert result["reuse_buffers_stride_neighbours_ms"] > 0
    assert result["checksum"] != 0
    return result


def main():
    with tempfile.TemporaryDirectory(prefix="matrixflow-pass39-") as td:
        exe = pathlib.Path(td) / "pass39"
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
            raise RuntimeError("Pass39 compile failed:\n" + build.stdout + build.stderr)

        smoke = run_case(exe, ["--smoke"], 2, 2)
        # Exercise independent periodic wraps and flattened strides beyond the smoke grid.
        side3 = run_case(exe, ["--tiles", "3", "--iterations", "3", "--repeats", "3"], 3, 3)
        print("PASS39_TEST_OK scalar_oracle_smoke=true multi_side_stride_exact=true")
        print(json.dumps({"smoke": smoke, "side3": side3}, indent=2))


if __name__ == "__main__":
    main()

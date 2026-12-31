"""Differentially verify a 4x4 FP4 processing array against the Python oracle."""
from __future__ import annotations

import re
import subprocess
import tempfile
from pathlib import Path

from matrixflow_fp4_dot16_reference import dot16, generate_test_vectors, pack_lanes

ROOT = Path(__file__).resolve().parents[2]
RTL = ROOT / "von_neumann" / "rtl"


def run(command: list[str]) -> str:
    completed = subprocess.run(command, cwd=ROOT, check=False, text=True,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if completed.returncode:
        raise RuntimeError(
            f"command failed ({completed.returncode}): {command!r}\n{completed.stdout}"
        )
    return completed.stdout


def main() -> None:
    vectors = list(generate_test_vectors())
    groups = [vectors[i:i + 16] for i in range(0, len(vectors) - 15, 16)]
    with tempfile.TemporaryDirectory(prefix="matrixflow-array4x4-") as temp:
        td = Path(temp)
        vf, exe = td / "array_vectors.txt", td / "array_tb"
        with vf.open("w", encoding="ascii") as out:
            for group in groups:
                for activations, weights in group:
                    result = dot16(activations, weights)
                    out.write(
                        f"{pack_lanes(activations):016x} "
                        f"{pack_lanes(weights):016x} "
                        f"{result.accum_q2 & 0xffff:04x} "
                        f"{result.fp4_result:x} {result.flags:x}\n"
                    )
        compile_log = run([
            "iverilog", "-g2012", "-Wall", "-s", "tb_matrixflow_fp4_array_4x4",
            "-o", str(exe),
            str(RTL / "matrixflow_fp4_dot16_e2m1.v"),
            str(RTL / "matrixflow_fp4_lattice_array.v"),
            str(RTL / "tb_matrixflow_fp4_array_4x4.v"),
        ])
        if compile_log.strip():
            print(compile_log, end="")
        output = run(["vvp", str(exe), f"+vectors={vf}"])
        match = re.search(r"FP4_ARRAY_4X4_PASS groups=(\d+) PEs=(\d+)", output)
        expected_pes = len(groups) * 16
        if not match or int(match.group(1)) != len(groups) or int(match.group(2)) != expected_pes:
            raise AssertionError(f"4x4 RTL did not confirm {expected_pes} PE results:\n{output}")
    print(f"PASS: 4x4 array produced {expected_pes} exact FP4 results")
    print("PASS: 16 independent ready/valid channels, parent completion event,")
    print("      and result retention under two-cycle back-pressure")


if __name__ == "__main__":
    main()

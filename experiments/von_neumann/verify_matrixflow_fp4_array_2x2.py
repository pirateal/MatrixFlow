"""Differentially verify the four-PE FP4 array and completion handshake."""
from __future__ import annotations

import re
import subprocess
import tempfile
from pathlib import Path

from matrixflow_fp4_dot16_reference import dot16, generate_test_vectors, pack_lanes

ROOT = Path(__file__).resolve().parents[2]
RTL = ROOT / "von_neumann" / "rtl"
CORE = RTL / "matrixflow_fp4_lattice_array.v"
ARRAY = RTL / "matrixflow_fp4_array_2x2.v"
DOT = RTL / "matrixflow_fp4_dot16_e2m1.v"
TB = RTL / "tb_matrixflow_fp4_array_2x2.v"


def run(command: list[str]) -> str:
    completed = subprocess.run(command, cwd=ROOT, check=False, text=True,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if completed.returncode:
        raise RuntimeError(
            f"command failed ({completed.returncode}): {command!r}\\n{completed.stdout}"
        )
    return completed.stdout


def main() -> None:
    vectors = list(generate_test_vectors())
    # Deterministically group the full existing vector corpus into four PEs.
    groups = [vectors[i:i + 4] for i in range(0, len(vectors) - 3, 4)]
    with tempfile.TemporaryDirectory(prefix="matrixflow-array-") as temp:
        td = Path(temp)
        vf, exe = td / "array_vectors.txt", td / "array_tb"
        with vf.open("w", encoding="ascii") as out:
            for group in groups:
                fields: list[str] = []
                for activations, weights in group:
                    result = dot16(activations, weights)
                    fields.extend([
                        f"{pack_lanes(activations):016x}",
                        f"{pack_lanes(weights):016x}",
                        f"{result.accum_q2 & 0xffff:04x}",
                        f"{result.fp4_result:x}",
                        f"{result.flags:x}",
                    ])
                out.write(" ".join(fields) + "\n")
        compile_log = run(["iverilog", "-g2012", "-Wall", "-s",
                           "tb_matrixflow_fp4_array_2x2", "-o", str(exe),
                           str(DOT), str(CORE), str(ARRAY), str(TB)])
        if compile_log.strip():
            print(compile_log, end="")
        output = run(["vvp", str(exe), f"+vectors={vf}"])
        match = re.search(r"FP4_ARRAY_2X2_PASS groups=(\d+) PEs=(\d+)", output)
        expected_pes = len(groups) * 4
        if not match or int(match.group(1)) != len(groups) or int(match.group(2)) != expected_pes:
            raise AssertionError(f"array RTL did not confirm {expected_pes} PEs:\n{output}")
    print(f"PASS: {expected_pes} exact FP4 PE results across {len(groups)} four-PE groups")
    print("PASS: registered result retention, independent ready/valid lanes,")
    print("      coarse completion event and back-pressure stability")


if __name__ == "__main__":
    main()

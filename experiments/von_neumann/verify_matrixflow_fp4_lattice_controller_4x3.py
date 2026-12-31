"""Verify a non-square 4x3 FP4 processing array and symbolic mesh controller."""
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
    groups = 32
    with tempfile.TemporaryDirectory(prefix="matrixflow-controller-4x3-") as temp:
        td = Path(temp)
        vf, exe = td / "controller_vectors.txt", td / "controller_tb"
        with vf.open("w", encoding="ascii") as out:
            for i in range(groups):
                for activations, weights in vectors[i * 12:(i + 1) * 12]:
                    result = dot16(activations, weights)
                    out.write(
                        f"{pack_lanes(activations):016x} "
                        f"{pack_lanes(weights):016x} "
                        f"{result.accum_q2 & 0xffff:04x} "
                        f"{result.fp4_result:x} {result.flags:x}\n"
                    )
        compile_log = run([
            "iverilog", "-g2012", "-Wall", "-s",
            "tb_matrixflow_fp4_lattice_controller_4x3", "-o", str(exe),
            str(RTL / "matrixflow_fp4_dot16_e2m1.v"),
            str(RTL / "matrixflow_fp4_lattice_array.v"),
            str(RTL / "matrixflow_lattice_mesh_4b.v"),
            str(RTL / "matrixflow_fp4_lattice_controller.v"),
            str(RTL / "tb_matrixflow_fp4_lattice_controller_4x3.v"),
        ])
        if compile_log.strip():
            print(compile_log, end="")
        output = run(["vvp", str(exe), f"+vectors={vf}", f"+groups={groups}"])
        match = re.search(
            r"FP4_LATTICE_CONTROLLER_4X3_PASS batches=(\d+) notifications=(\d+) mesh_updates=(\d+)",
            output,
        )
        if not match or int(match.group(1)) != groups or int(match.group(2)) <= 0 or int(match.group(3)) <= 0:
            raise AssertionError(f"4x3 controller did not pass {groups} batches:\n{output}")
    print(f"PASS: {groups} end-to-end 4x3 FP4/lattice batches ({groups * 12} PE results)")
    print("PASS: non-square topology, separate numeric/control paths, event back-pressure")
    print("PASS: mesh convergence and complete batch-drain handshake")


if __name__ == "__main__":
    main()

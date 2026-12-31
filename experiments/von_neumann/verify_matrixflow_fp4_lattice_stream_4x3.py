"""Verify serial activation/weight staging into a 4x3 FP4/lattice fabric."""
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
    with tempfile.TemporaryDirectory(prefix="matrixflow-stream-4x3-") as temp:
        td = Path(temp)
        vf, exe = td / "stream_vectors.txt", td / "stream_tb"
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
            "tb_matrixflow_fp4_lattice_stream_4x3", "-o", str(exe),
            str(RTL / "matrixflow_fp4_dot16_e2m1.v"),
            str(RTL / "matrixflow_fp4_lattice_array.v"),
            str(RTL / "matrixflow_lattice_mesh_4b.v"),
            str(RTL / "matrixflow_fp4_lattice_controller.v"),
            str(RTL / "matrixflow_fp4_lattice_stream.v"),
            str(RTL / "tb_matrixflow_fp4_lattice_stream_4x3.v"),
        ])
        if compile_log.strip():
            print(compile_log, end="")
        output = run(["vvp", str(exe), f"+vectors={vf}", f"+groups={groups}"])
        match = re.search(
            r"FP4_LATTICE_STREAM_4X3_PASS batches=(\d+) streamed_vectors=(\d+) notifications=(\d+) mesh_updates=(\d+)",
            output,
        )
        if not match or int(match.group(1)) != groups or int(match.group(2)) != groups * 12 or int(match.group(3)) <= 0 or int(match.group(4)) <= 0:
            raise AssertionError(f"streaming integration did not pass:\n{output}")
    print(f"PASS: {groups} streamed 4x3 batches ({groups * 12} independently staged PE vectors)")
    print("PASS: complete-batch launch, numerical result integrity and output back-pressure")
    print("PASS: lattice completion events and batch-drain handshake")


if __name__ == "__main__":
    main()

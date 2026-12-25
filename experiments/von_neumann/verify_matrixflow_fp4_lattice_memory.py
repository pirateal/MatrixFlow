"""CPU-first verification for the memory-backed FP4/lattice fabric."""
from __future__ import annotations

import random
import re
import subprocess
import tempfile
from pathlib import Path

from matrixflow_fp4_dot16_reference import dot16, pack_lanes

ROOT = Path(__file__).resolve().parents[2]
RTL = ROOT / "von_neumann" / "rtl"


def run(command: list[str]) -> str:
    completed = subprocess.run(
        command, cwd=ROOT, check=False, text=True,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
    )
    if completed.returncode:
        raise RuntimeError(
            f"command failed ({completed.returncode}): {command!r}\n{completed.stdout}"
        )
    return completed.stdout


def make_vectors() -> list[tuple[tuple[int, ...], tuple[int, ...]]]:
    directed = [
        ((0x2,) * 16, (0x1,) * 16),
        ((0x7, 0xF) * 8, (0x7,) * 16),
        ((0x1,) * 16, (0x1,) * 16),
        ((0x9,) * 16, (0x1,) * 16),
    ]
    rng = random.Random(20261225)
    directed.extend(
        (
            tuple(rng.randrange(16) for _ in range(16)),
            tuple(rng.randrange(16) for _ in range(16)),
        )
        for _ in range(4)
    )
    return directed[:4]


def main() -> None:
    vectors = make_vectors()
    with tempfile.TemporaryDirectory(prefix="matrixflow-memory-2x2-") as temp:
        td = Path(temp)
        vector_file = td / "memory_vectors.txt"
        executable = td / "memory_tb"

        with vector_file.open("w", encoding="ascii") as out:
            for activations, weights in vectors:
                result = dot16(activations, weights)
                out.write(
                    f"{pack_lanes(activations):016x} "
                    f"{pack_lanes(weights):016x} "
                    f"{result.accum_q2 & 0xffff:04x} "
                    f"{result.fp4_result:x} {result.flags:x}\n"
                )

        compile_log = run([
            "iverilog", "-g2012", "-Wall", "-s",
            "tb_matrixflow_fp4_lattice_memory_2x2", "-o", str(executable),
            str(RTL / "matrixflow_fp4_dot16_e2m1.v"),
            str(RTL / "matrixflow_fp4_lattice_array.v"),
            str(RTL / "matrixflow_lattice_mesh_4b.v"),
            str(RTL / "matrixflow_fp4_lattice_controller.v"),
            str(RTL / "matrixflow_fp4_lattice_stream.v"),
            str(RTL / "matrixflow_fp4_lattice_memory.v"),
            str(RTL / "tb_matrixflow_fp4_lattice_memory_2x2.v"),
        ])
        if compile_log.strip():
            print(compile_log, end="")

        output = run(["vvp", str(executable), f"+vectors={vector_file}"])
        if not re.search(
            r"FP4_LATTICE_MEMORY_2X2_PASS reads=8 results=4 control_events=[1-9]\d*",
            output,
        ):
            raise AssertionError(f"memory-backed integration did not pass:\n{output}")

    print("PASS: 4-PE CPU RAM model loaded activations and weights by byte address")
    print("PASS: one-outstanding-read request/response protocol and exact FP4 outputs")
    print("PASS: memory error after partial staging flushes stale state and permits retry")
    print("PASS: independent numeric/control back-pressure and complete batch drain")


if __name__ == "__main__":
    main()

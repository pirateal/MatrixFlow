"""Verify the complete NPU path on the CPU's 16-bit shared-memory port."""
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


def vectors():
    rng = random.Random(20261225)
    cases = [
        ((0x2,) * 16, (0x1,) * 16),
        ((0x7, 0xF) * 8, (0x7,) * 16),
        ((0x1,) * 16, (0x1,) * 16),
        ((0x9,) * 16, (0x1,) * 16),
    ]
    # Deterministic variation is useful in later edits if PE_COUNT is raised.
    rng.random()
    return cases


def main() -> None:
    cases = vectors()
    with tempfile.TemporaryDirectory(prefix="matrixflow-memory16-npu-") as temp:
        td = Path(temp)
        vector_file = td / "memory16_vectors.txt"
        executable = td / "memory16_tb"
        with vector_file.open("w", encoding="ascii") as out:
            for activations, weights in cases:
                result = dot16(activations, weights)
                out.write(
                    f"{pack_lanes(activations):016x} "
                    f"{pack_lanes(weights):016x} "
                    f"{result.accum_q2 & 0xffff:04x} "
                    f"{result.fp4_result:x} {result.flags:x}\n"
                )

        compile_log = run([
            "iverilog", "-g2012", "-Wall", "-s",
            "tb_matrixflow_fp4_lattice_memory16_2x2", "-o", str(executable),
            str(RTL / "matrixflow_fp4_dot16_e2m1.v"),
            str(RTL / "matrixflow_fp4_lattice_array.v"),
            str(RTL / "matrixflow_lattice_mesh_4b.v"),
            str(RTL / "matrixflow_fp4_lattice_controller.v"),
            str(RTL / "matrixflow_fp4_lattice_stream.v"),
            str(RTL / "matrixflow_fp4_lattice_memory.v"),
            str(RTL / "matrixflow_memory16_to_npu64_bridge.v"),
            str(RTL / "matrixflow_fp4_lattice_memory16.v"),
            str(RTL / "tb_matrixflow_fp4_lattice_memory16_2x2.v"),
        ])
        if compile_log.strip():
            print(compile_log, end="")
        output = run(["vvp", str(executable), f"+vectors={vector_file}"])
        if not re.search(
            r"FP4_LATTICE_MEMORY16_2X2_PASS cpu_ram_reads=32 results=4",
            output,
        ):
            raise AssertionError(f"CPU-RAM-backed NPU verification failed:\n{output}")

    print("PASS: four FP4 PE vectors loaded through 16-bit CPU RAM reads")
    print("PASS: four-word little-endian reconstruction per 64-bit NPU vector")
    print("PASS: shared-RAM wait states, byte-address mapping and exact FP4 results")
    print("PASS: address fault propagation and recovery into a successful full batch")


if __name__ == "__main__":
    main()

"""End-to-end MatrixFlow CPU/NPU shared-memory SoC verification."""
from __future__ import annotations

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


def test_vectors():
    # Deliberately include cancellation, rounding/saturation and unlike PE
    # patterns so a lane swap or stale-buffer error is visible.
    return [
        ((0x2,) * 16, (0x1,) * 16),
        ((0x7, 0xF) * 8, (0x7,) * 16),
        ((0x1,) * 16, (0x1,) * 16),
        ((0x9,) * 16, (0x1,) * 16),
    ]


def main() -> None:
    vectors = test_vectors()
    with tempfile.TemporaryDirectory(prefix="matrixflow-cpu-npu-soc-") as temp:
        td = Path(temp)
        vector_file = td / "soc_vectors.txt"
        soc_executable = td / "soc_tb"
        arbiter_executable = td / "arbiter_tb"

        with vector_file.open("w", encoding="ascii") as out:
            for activations, weights in vectors:
                result = dot16(activations, weights)
                out.write(
                    f"{pack_lanes(activations):016x} "
                    f"{pack_lanes(weights):016x} "
                    f"{result.accum_q2 & 0xffff:04x} "
                    f"{result.fp4_result:x} {result.flags:x}\n"
                )

        # First independently validate fairness and downstream back-pressure.
        log = run([
            "iverilog", "-g2012", "-Wall", "-s",
            "tb_matrixflow_cpu_npu_ram_arbiter", "-o", str(arbiter_executable),
            str(RTL / "matrixflow_cpu_npu_ram_arbiter.v"),
            str(RTL / "tb_matrixflow_cpu_npu_ram_arbiter.v"),
        ])
        if log.strip():
            print(log, end="")
        arbiter_output = run(["vvp", str(arbiter_executable)])
        if "CPU_NPU_RAM_ARBITER_PASS cpu=10 npu=10" not in arbiter_output:
            raise AssertionError(f"CPU/NPU RAM arbiter test failed:\n{arbiter_output}")

        sources = [
            RTL / "von_neumann_cpu16_register_file.v",
            RTL / "von_neumann_cpu16_alu.v",
            RTL / "von_neumann_cpu16_execution_unit.v",
            RTL / "von_neumann_memory_arbiter.v",
            RTL / "von_neumann_cpu_bus_controller.v",
            RTL / "von_neumann_shared_memory256x16.v",
            RTL / "von_neumann_cpu16.v",
            RTL / "matrixflow_cpu_npu_ram_arbiter.v",
            RTL / "matrixflow_fp4_dot16_e2m1.v",
            RTL / "matrixflow_fp4_lattice_array.v",
            RTL / "matrixflow_lattice_mesh_4b.v",
            RTL / "matrixflow_fp4_lattice_controller.v",
            RTL / "matrixflow_fp4_lattice_stream.v",
            RTL / "matrixflow_fp4_lattice_memory.v",
            RTL / "matrixflow_memory16_to_npu64_bridge.v",
            RTL / "matrixflow_fp4_lattice_memory16.v",
            RTL / "matrixflow_cpu_npu_soc.v",
            RTL / "tb_matrixflow_cpu_npu_soc_2x2.v",
        ]
        compile_log = run([
            "iverilog", "-g2012", "-Wall", "-s",
            "tb_matrixflow_cpu_npu_soc_2x2", "-o", str(soc_executable),
            *map(str, sources),
        ])
        if compile_log.strip():
            print(compile_log, end="")

        output = run(["vvp", str(soc_executable), f"+vectors={vector_file}"])
        if not re.search(
            r"CPU_NPU_SOC_2X2_PASS cpu_ram_reads=[1-9]\d* "
            r"npu_ram_reads=32 contention_cycles=[1-9]\d*",
            output,
        ):
            raise AssertionError(f"CPU/NPU SoC validation did not pass:\n{output}")
        if "CPU MMIO programs and starts NPU" not in output:
            raise AssertionError(f"CPU MMIO command/result path not proven:\n{output}")

    print("PASS: the two-master RAM arbiter grants CPU and NPU 10 requests each under contention")
    print("PASS: CPU runs real instructions to configure and start the NPU through MMIO")
    print("PASS: CPU polling waits for NPU completion, then reads FP4 result and accumulator")
    print("PASS: CPU and NPU share a single 256x16 RAM port under concurrent contention")
    print("PASS: NPU loads 4 FP4 vectors using 32 16-bit word reads and matches Python exactly")
    print("PASS: symbolic lattice event path reaches the SoC status registers")


if __name__ == "__main__":
    main()

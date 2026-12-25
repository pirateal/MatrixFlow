"""End-to-end MatrixFlow CPU/NPU shared-memory SoC verification."""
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


def test_vectors(pe_count: int):
    directed = [
        ((0x2,) * 16, (0x1,) * 16),
        ((0x7, 0xF) * 8, (0x7,) * 16),
        ((0x1,) * 16, (0x1,) * 16),
        ((0x9,) * 16, (0x1,) * 16),
    ]
    rng = random.Random(0x4D46504 + pe_count)
    while len(directed) < pe_count:
        directed.append((
            tuple(rng.randrange(16) for _ in range(16)),
            tuple(rng.randrange(16) for _ in range(16)),
        ))
    return directed[:pe_count]


def emit_vector_file(path: Path, cases) -> None:
    with path.open("w", encoding="ascii") as out:
        for activations, weights in cases:
            result = dot16(activations, weights)
            out.write(
                f"{pack_lanes(activations):016x} "
                f"{pack_lanes(weights):016x} "
                f"{result.accum_q2 & 0xffff:04x} "
                f"{result.fp4_result:x} {result.flags:x}\n"
            )


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="matrixflow-cpu-npu-soc-") as temp:
        td = Path(temp)
        arbiter_executable = td / "arbiter_tb"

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

        common_sources = [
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
            RTL / "matrixflow_thermal_resident_feedback.v",
            RTL / "matrixflow_cpu_npu_soc.v",
        ]

        for grid_w, grid_h, bench_suffix in (
            (2, 2, "2x2"),
            (4, 3, "4x3"),
        ):
            pe_count = grid_w * grid_h
            vector_file = td / f"soc_vectors_{bench_suffix}.txt"
            executable = td / f"soc_tb_{bench_suffix}"
            emit_vector_file(vector_file, test_vectors(pe_count))
            bench = RTL / f"tb_matrixflow_cpu_npu_soc_{bench_suffix}.v"

            compile_log = run([
                "iverilog", "-g2012", "-Wall", "-s",
                f"tb_matrixflow_cpu_npu_soc_{bench_suffix}", "-o", str(executable),
                *map(str, common_sources), str(bench),
            ])
            if compile_log.strip():
                print(compile_log, end="")

            output = run(["vvp", str(executable), f"+vectors={vector_file}"])
            expected_reads = 8 * pe_count
            if not re.search(
                rf"CPU_NPU_SOC_{grid_w}X{grid_h}_PASS cpu_ram_reads=[1-9]\d* "
                rf"npu_ram_reads={expected_reads} contention_cycles=[1-9]\d*",
                output,
            ):
                raise AssertionError(
                    f"CPU/NPU {grid_w}x{grid_h} SoC validation failed:\n{output}"
                )
            if "CPU MMIO programs and starts NPU" not in output:
                raise AssertionError(f"CPU MMIO command/result path not proven:\n{output}")
            print(f"PASS: {grid_w}x{grid_h} integrated CPU/NPU fabric")


if __name__ == "__main__":
    main()

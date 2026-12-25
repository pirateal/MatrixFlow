#!/usr/bin/env python3
"""Differentially compare CPU16 RTL retirement state with the Python model."""
from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REFERENCE_DIR = ROOT / "von_neumann" / "reference"
sys.path.insert(0, str(REFERENCE_DIR))

from cpu16 import CPU16, encode_branch, encode_imm, encode_indirect, encode_r  # noqa: E402

RTL = ROOT / "von_neumann" / "rtl"
TB = RTL / "tb_von_neumann_cpu16_reference_diff.v"


def main_program() -> list[int]:
    program = [0] * 28
    program[0] = encode_imm(0x1, 1, 0x12)
    program[1] = encode_imm(0x1, 2, 0x34)
    program[2] = encode_r(0x2, 3, 1, 2)
    program[3] = encode_imm(0x7, 3, 0x80)
    program[4] = encode_imm(0x6, 4, 0x80)
    program[5] = encode_r(0x3, 5, 3, 4)
    program[6] = encode_branch(0x9, 8)       # taken JZ
    program[7] = encode_imm(0x1, 6, 0xEE)    # skipped
    program[8] = encode_imm(0x1, 6, 0x90)
    program[9] = encode_imm(0x1, 7, 0x5A)
    program[10] = encode_branch(0x9, 12)     # not-taken JZ
    program[11] = encode_imm(0x1, 7, 0x6B)
    program[12] = encode_indirect(0xB, 7, 6)  # STORER
    program[13] = encode_indirect(0xA, 2, 6)  # LOADR
    program[14] = encode_r(0xE, 3, 1, 2, low=0)  # SUB
    program[15] = encode_r(0xE, 4, 3, 1, low=1)  # SHL
    program[16] = encode_r(0xE, 5, 4, 1, low=2)  # SHR
    program[17] = encode_r(0xE, 0, 5, 5, low=3)  # CMP
    program[18] = encode_branch(0xC, 22)     # CALL, saves 19
    program[19] = 0xF000                     # HALT after returns
    program[22] = encode_branch(0xC, 26)     # nested CALL, saves 23
    program[23] = 0xD000                     # RET
    program[26] = encode_imm(0x1, 1, 0x01)
    program[27] = 0xD000                     # RET
    return program


def scenario_program(name: str) -> tuple[list[int], int]:
    if name == "main":
        return main_program(), 0xE0
    if name == "underflow":
        return [0xD000], 0xE0
    if name == "overflow":
        return [encode_branch(0xC, 0)], 0xFE
    if name == "illegal":
        return [encode_r(0xE, 0, 0, 0, low=4)], 0xE0
    raise ValueError(f"unknown scenario: {name}")


def capture_reference(program: list[int], stack_bottom: int) -> tuple[list[int], list[dict]]:
    machine = CPU16(stack_top=0xFF, stack_bottom=stack_bottom)
    machine.load_program(program)
    initial_memory = list(machine.memory)
    trace: list[dict] = []

    for _ in range(10000):
        if machine.halted:
            break
        machine.step()
        packed_registers = sum(
            (value & 0xFFFF) << (16 * index)
            for index, value in enumerate(machine.registers)
        )
        trace.append({
            "pc": machine.pc,
            "halted": int(machine.halted),
            "registers": packed_registers,
            "zero": int(machine.zero_flag),
            "stack_pointer": machine.stack_pointer,
            "stack_fault": int(machine.debug_stack_fault),
            "fault": int(machine.debug_fault),
            "memory": list(machine.memory),
        })
    if not machine.halted:
        raise RuntimeError(f"reference model did not halt: pc=0x{machine.pc:02X}")
    if not trace:
        raise RuntimeError("reference model produced an empty trace")
    return initial_memory, trace


def write_hex(path: Path, values: list[int], digits: int) -> None:
    path.write_text("".join(f"{value:0{digits}X}\n" for value in values), encoding="ascii")


def run_case(
    *,
    scenario: str,
    rf_layout: int,
    wait_cycles: int,
) -> None:
    program, stack_bottom = scenario_program(scenario)
    initial_memory, trace = capture_reference(program, stack_bottom)
    iverilog = shutil.which("iverilog")
    vvp = shutil.which("vvp")
    if not iverilog or not vvp:
        raise RuntimeError("iverilog and vvp must be installed for CPU16 RTL differential testing")

    sources = [
        RTL / "von_neumann_shared_memory256x16.v",
        RTL / "von_neumann_memory_arbiter.v",
        RTL / "von_neumann_cpu_bus_controller.v",
        RTL / "von_neumann_cpu16_register_file.v",
        RTL / "von_neumann_cpu16_alu.v",
        RTL / "von_neumann_cpu16_execution_unit.v",
        RTL / "von_neumann_cpu16.v",
        TB,
    ]

    with tempfile.TemporaryDirectory(prefix="matrixflow-cpu16-diff-") as temp:
        work = Path(temp)
        write_hex(work / "initial_memory.hex", initial_memory, 4)
        write_hex(work / "expected_pc.hex", [row["pc"] for row in trace], 2)
        write_hex(work / "expected_halted.hex", [row["halted"] for row in trace], 1)
        write_hex(work / "expected_registers.hex", [row["registers"] for row in trace], 32)
        write_hex(work / "expected_zero_flag.hex", [row["zero"] for row in trace], 1)
        write_hex(work / "expected_stack_pointer.hex", [row["stack_pointer"] for row in trace], 2)
        write_hex(work / "expected_stack_fault.hex", [row["stack_fault"] for row in trace], 1)
        write_hex(work / "expected_fault.hex", [row["fault"] for row in trace], 1)
        expected_memory = [word for row in trace for word in row["memory"]]
        write_hex(work / "expected_memory.hex", expected_memory, 4)

        executable = work / "cpu16_reference_diff.vvp"
        command = [
            iverilog, "-g2012", "-Wall",
            "-s", "tb_von_neumann_cpu16_reference_diff",
            f"-Ptb_von_neumann_cpu16_reference_diff.EXPECTED_STEPS={len(trace)}",
            f"-Ptb_von_neumann_cpu16_reference_diff.MEMORY_WAIT_CYCLES={wait_cycles}",
            f"-Ptb_von_neumann_cpu16_reference_diff.RF_LAYOUT={rf_layout}",
            f"-Ptb_von_neumann_cpu16_reference_diff.STACK_TOP=255",
            f"-Ptb_von_neumann_cpu16_reference_diff.STACK_BOTTOM={stack_bottom}",
            "-o", str(executable),
            *[str(source) for source in sources],
        ]
        compiled = subprocess.run(
            command, cwd=work, text=True, capture_output=True, check=False, timeout=120
        )
        if compiled.returncode != 0:
            raise RuntimeError(
                "Icarus compilation failed:\n" + compiled.stdout + compiled.stderr
            )
        simulated = subprocess.run(
            [vvp, str(executable)],
            cwd=work,
            text=True,
            capture_output=True,
            check=False,
            timeout=120,
        )
        if simulated.returncode != 0:
            raise RuntimeError(
                f"RTL differential failed ({scenario}, RF={rf_layout}, wait={wait_cycles}):\n"
                + simulated.stdout + simulated.stderr
            )
        print(simulated.stdout.strip())


def main() -> None:
    cases = []
    for layout in range(5):
        for wait in (0, 1, 3):
            cases.append(("main", layout, wait))
    for scenario in ("underflow", "overflow", "illegal"):
        for wait in (0, 3):
            cases.append((scenario, 0, wait))

    for scenario, layout, wait in cases:
        run_case(scenario=scenario, rf_layout=layout, wait_cycles=wait)
    print(f"PASS: {len(cases)} CPU16 Python/RTL differential configurations")


if __name__ == "__main__":
    main()

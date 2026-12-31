"""Compile the lattice tile and compare 80 RTL runs with the Python golden model."""
from __future__ import annotations

import re
import subprocess
import tempfile
from pathlib import Path

from matrixflow_lattice_tile_reference import run_reference


ROOT = Path(__file__).resolve().parents[2]
RTL = ROOT / "von_neumann" / "rtl" / "matrixflow_lattice_tile_4b.v"
TESTBENCH = ROOT / "von_neumann" / "rtl" / "tb_matrixflow_lattice_tile_4b.v"


def run_checked(command: list[str], *, cwd: Path) -> str:
    completed = subprocess.run(
        command,
        cwd=cwd,
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    return completed.stdout


def decode_states(packed_hex: str) -> tuple[int, int, int, int, int]:
    packed = int(packed_hex, 16)
    return tuple((packed >> (4 * node)) & 0xF for node in range(5))  # type: ignore[return-value]


def main() -> None:
    if not RTL.is_file() or not TESTBENCH.is_file():
        raise FileNotFoundError("lattice tile RTL or testbench is missing")

    with tempfile.TemporaryDirectory(prefix="matrixflow-lattice-") as temp_dir:
        executable = Path(temp_dir) / "lattice_tile_tb"
        compile_output = run_checked(
            [
                "iverilog", "-g2012", "-Wall",
                "-s", "tb_matrixflow_lattice_tile_4b",
                "-o", str(executable), str(RTL), str(TESTBENCH),
            ],
            cwd=ROOT,
        )
        if compile_output.strip():
            print(compile_output, end="")

        cases = 0
        for seed_node in range(5):
            for drive_value in range(16):
                output = run_checked(
                    [
                        "vvp", str(executable),
                        f"+node={seed_node}", f"+value={drive_value}",
                    ],
                    cwd=ROOT,
                )
                match = re.search(r"RESULT\s+([0-9a-fA-F]{5})\s+UPDATES\s+(\d+)", output)
                if match is None:
                    raise AssertionError(
                        f"RTL did not return a result for node={seed_node}, "
                        f"value={drive_value}:\n{output}"
                    )
                rtl_states = decode_states(match.group(1))
                rtl_updates = int(match.group(2))
                expected = run_reference(seed_node, drive_value)
                if rtl_states != expected.states or rtl_updates != expected.work_updates:
                    raise AssertionError(
                        f"Mismatch for node={seed_node}, value={drive_value}: "
                        f"RTL states={rtl_states}, updates={rtl_updates}; "
                        f"Python states={expected.states}, "
                        f"updates={expected.work_updates}"
                    )
                cases += 1

        protocol_output = run_checked(
            ["vvp", str(executable), "+protocol"],
            cwd=ROOT,
        )
        if "PROTOCOL_PASS" not in protocol_output:
            raise AssertionError(f"RTL protocol checks did not pass:\n{protocol_output}")

    print(f"PASS: {cases} Python/RTL differential injection cases")
    print("PASS: monotonic state, event deduplication, coarse/fine feedback,")
    print("      stable request payload under back-pressure and dirty refresh")


if __name__ == "__main__":
    main()

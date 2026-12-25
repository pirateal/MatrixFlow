"""Compile parameterized lattice meshes and compare against Python reference."""
from __future__ import annotations

import re
import subprocess
import tempfile
from pathlib import Path

from matrixflow_lattice_mesh_reference import run_mesh_reference


ROOT = Path(__file__).resolve().parents[2]
RTL = ROOT / "von_neumann" / "rtl" / "matrixflow_lattice_mesh_4b.v"
TESTBENCH = ROOT / "von_neumann" / "rtl" / "tb_matrixflow_lattice_mesh_4b.v"
GEOMETRIES = ((2, 2), (3, 2), (4, 3))


def run_checked(command: list[str]) -> str:
    completed = subprocess.run(
        command,
        cwd=ROOT,
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    return completed.stdout


def decode_states(packed_hex: str, node_count: int) -> tuple[int, ...]:
    packed = int(packed_hex, 16)
    return tuple((packed >> (4 * node)) & 0xF for node in range(node_count))


def verify_geometry(grid_w: int, grid_h: int, temp_dir: Path) -> int:
    node_count = grid_w * grid_h + 1
    executable = temp_dir / f"mesh_{grid_w}x{grid_h}"
    compile_output = run_checked([
        "iverilog", "-g2012", "-Wall",
        f"-Ptb_matrixflow_lattice_mesh_4b.GRID_W={grid_w}",
        f"-Ptb_matrixflow_lattice_mesh_4b.GRID_H={grid_h}",
        "-s", "tb_matrixflow_lattice_mesh_4b",
        "-o", str(executable), str(RTL), str(TESTBENCH),
    ])
    if compile_output.strip():
        print(compile_output, end="")

    cases = 0
    for seed_node in range(node_count):
        for drive_value in range(16):
            output = run_checked([
                "vvp", str(executable),
                f"+node={seed_node}", f"+value={drive_value}",
            ])
            match = re.search(r"MESH_RESULT\s+([0-9a-fA-F]+)\s+UPDATES\s+(\d+)", output)
            if match is None:
                raise AssertionError(
                    f"missing RTL result for grid={grid_w}x{grid_h}, "
                    f"node={seed_node}, value={drive_value}:\n{output}"
                )
            observed = decode_states(match.group(1), node_count)
            observed_updates = int(match.group(2))
            expected = run_mesh_reference(grid_w, grid_h, seed_node, drive_value)
            if observed != expected.states or observed_updates != expected.work_updates:
                raise AssertionError(
                    f"mismatch grid={grid_w}x{grid_h}, node={seed_node}, "
                    f"value={drive_value}: RTL={observed}/{observed_updates}; "
                    f"Python={expected.states}/{expected.work_updates}"
                )
            cases += 1

    protocol = run_checked(["vvp", str(executable), "+protocol"])
    if "MESH_PROTOCOL_PASS" not in protocol:
        raise AssertionError(f"protocol check failed for {grid_w}x{grid_h}:\n{protocol}")
    return cases


def main() -> None:
    if not RTL.is_file() or not TESTBENCH.is_file():
        raise FileNotFoundError("parameterized mesh RTL or testbench is missing")
    with tempfile.TemporaryDirectory(prefix="matrixflow-mesh-") as temp:
        temp_dir = Path(temp)
        total = 0
        for grid_w, grid_h in GEOMETRIES:
            count = verify_geometry(grid_w, grid_h, temp_dir)
            total += count
            print(f"PASS: {count} exact RTL/Python cases for {grid_w}x{grid_h} mesh")
        print(f"PASS: {total} exact RTL/Python cases across {len(GEOMETRIES)} geometries")
        print("PASS: out-of-range input rejection and output stability under back-pressure")


if __name__ == "__main__":
    main()

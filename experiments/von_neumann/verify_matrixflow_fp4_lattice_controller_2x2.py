"""Verify the FP4-to-lattice controller integration against the FP4 oracle."""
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
    # Keep the end-to-end controller regression compact; the isolated FP4
    # units and 2x2/4x4 arrays already run the full exhaustive corpus.
    groups = [vectors[i:i + 4] for i in range(0, min(len(vectors), 512), 4)]
    with tempfile.TemporaryDirectory(prefix="matrixflow-controller-") as temp:
        td = Path(temp)
        vf, exe = td / "controller_vectors.txt", td / "controller_tb"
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
        compile_log = run([
            "iverilog", "-g2012", "-Wall", "-s",
            "tb_matrixflow_fp4_lattice_controller_2x2", "-o", str(exe),
            str(RTL / "matrixflow_fp4_dot16_e2m1.v"),
            str(RTL / "matrixflow_fp4_lattice_array.v"),
            str(RTL / "matrixflow_fp4_array_2x2.v"),
            str(RTL / "matrixflow_lattice_mesh_4b.v"),
            str(RTL / "matrixflow_fp4_lattice_controller.v"),
            str(RTL / "matrixflow_fp4_lattice_controller_2x2.v"),
            str(RTL / "tb_matrixflow_fp4_lattice_controller_2x2.v"),
        ])
        if compile_log.strip():
            print(compile_log, end="")
        output = run(["vvp", str(exe), f"+vectors={vf}"])
        match = re.search(
            r"FP4_LATTICE_CONTROLLER_PASS batches=(\d+) notifications=(\d+) mesh_updates=(\d+)",
            output,
        )
        if not match or int(match.group(1)) != len(groups) or int(match.group(2)) <= 0 or int(match.group(3)) <= 0:
            raise AssertionError(f"controller integration did not pass {len(groups)} batches:\n{output}")
    print(f"PASS: {len(groups)} end-to-end 2x2 FP4 compute batches")
    print("PASS: FP4 results match the Python oracle; numerical result buses are")
    print("      separate from symbolic lattice events and notifications")
    print("PASS: lattice output and FP4 result back-pressure, mesh drain, batch completion")


if __name__ == "__main__":
    main()

"""Generate golden vectors, then compare a 16-lane FP4 RTL dot unit."""
from __future__ import annotations

import re
import subprocess
import tempfile
from pathlib import Path

from matrixflow_fp4_dot16_reference import dot16, generate_test_vectors, pack_lanes


ROOT = Path(__file__).resolve().parents[2]
RTL = ROOT / "von_neumann" / "rtl" / "matrixflow_fp4_dot16_e2m1.v"
TESTBENCH = ROOT / "von_neumann" / "rtl" / "tb_matrixflow_fp4_dot16_e2m1.v"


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


def main() -> None:
    if not RTL.is_file() or not TESTBENCH.is_file():
        raise FileNotFoundError("FP4 dot RTL or testbench is missing")

    with tempfile.TemporaryDirectory(prefix="matrixflow-fp4-") as temp:
        temp_dir = Path(temp)
        vectors_file = temp_dir / "fp4_dot16_vectors.txt"
        vector_count = 0

        with vectors_file.open("w", encoding="ascii") as handle:
            for activations, weights in generate_test_vectors():
                expected = dot16(activations, weights)
                flags = expected.flags
                handle.write(
                    f"{pack_lanes(activations):016x} "
                    f"{pack_lanes(weights):016x} "
                    f"{expected.accum_q2 & 0xffff:04x} "
                    f"{expected.fp4_result:x} {flags:x}\n"
                )
                vector_count += 1

        executable = temp_dir / "fp4_dot16_tb"
        compile_output = run_checked([
            "iverilog", "-g2012", "-Wall",
            "-s", "tb_matrixflow_fp4_dot16_e2m1",
            "-o", str(executable), str(RTL), str(TESTBENCH),
        ])
        if compile_output.strip():
            print(compile_output, end="")

        output = run_checked(["vvp", str(executable), f"+vectors={vectors_file}"])
        match = re.search(r"FP4_DOT16_PASS\s+vectors=(\d+)", output)
        if match is None or int(match.group(1)) != vector_count:
            raise AssertionError(
                f"RTL testbench did not confirm all vectors ({vector_count}):\n{output}"
            )

    print(f"PASS: {vector_count} exact FP4 E2M1 dot-product vectors")
    print("PASS: all 16 encodings, lane positions, signed cancellation,")
    print("      round-once accumulation, ties-even, saturation and status flags")


if __name__ == "__main__":
    main()

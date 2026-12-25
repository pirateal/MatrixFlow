"""Compile and run the 16-bit RAM to 64-bit NPU vector bridge test."""
from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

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


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="matrixflow-ram-bridge-") as temp:
        executable = Path(temp) / "bridge_tb"
        compile_log = run([
            "iverilog", "-g2012", "-Wall", "-s",
            "tb_matrixflow_memory16_to_npu64_bridge", "-o", str(executable),
            str(RTL / "matrixflow_memory16_to_npu64_bridge.v"),
            str(RTL / "tb_matrixflow_memory16_to_npu64_bridge.v"),
        ])
        if compile_log.strip():
            print(compile_log, end="")
        output = run(["vvp", str(executable)])
        if "MEMORY16_TO_NPU64_BRIDGE_PASS reads=8 invalid_addresses=2" not in output:
            raise AssertionError(f"memory width bridge did not pass:\n{output}")

    print("PASS: four sequential 16-bit CPU RAM reads reconstruct each 64-bit NPU vector")
    print("PASS: little-endian word ordering, request stability and response back-pressure")
    print("PASS: misaligned and out-of-range 64-bit addresses rejected without RAM access")


if __name__ == "__main__":
    main()

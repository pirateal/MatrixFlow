"""Run a multi-step thermal physics demo through the integrated MatrixFlow RTL."""
from __future__ import annotations
import argparse
import csv
import re
import subprocess
import tempfile
from pathlib import Path

from matrixflow_fp4_dot16_reference import pack_lanes
from matrixflow_thermal_diffusion import (
    GRID_W, PE_COUNT, build_step_cases, format_grid, initial_temperature,
    max_abs_error, fp32_step, rmse,
)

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


def write_vectors(path: Path, cases) -> None:
    with path.open("w", encoding="ascii") as out:
        for case in cases:
            out.write(
                f"{pack_lanes(case.activations):016x} "
                f"{pack_lanes(case.weights):016x} "
                f"{case.result.accum_q2 & 0xffff:04x} "
                f"{case.result.fp4_result:x} {case.result.flags:x}\n"
            )


def parse_output(output: str):
    rows = {}
    pattern = re.compile(
        r"THERMAL_PE pe=(\d+) accum_q2=(-?\d+) fp4=([0-9a-fA-F]+) "
        r"flags=([0-9a-fA-F]+) cpu_word=(-?\d+)"
    )
    for m in pattern.finditer(output):
        rows[int(m.group(1))] = {
            "accum_q2": int(m.group(2)), "fp4": int(m.group(3), 16),
            "flags": int(m.group(4), 16), "cpu_word": int(m.group(5)),
        }
    m = re.search(
        r"THERMAL_METRICS total_cycles=(\d+) npu_cycles=(\d+) "
        r"npu_words=(\d+) cpu_reads=(\d+) cpu_writes=(\d+) contention=(\d+)",
        output,
    )
    if not m:
        raise AssertionError(f"thermal metrics missing from RTL output:\n{output}")
    names = ("total_cycles", "npu_cycles", "npu_words", "cpu_reads", "cpu_writes", "contention")
    metrics = {name: int(value) for name, value in zip(names, m.groups())}
    if len(rows) != PE_COUNT or set(rows) != set(range(PE_COUNT)):
        raise AssertionError(f"expected twelve RTL PE results, got {sorted(rows)}:\n{output}")
    return rows, metrics


def compile_thermal_tb(executable: Path) -> None:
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
        RTL / "matrixflow_thermal_resident_feedback.v",
        RTL / "matrixflow_cpu_npu_soc.v",
        RTL / "tb_matrixflow_thermal_diffusion_4x3.v",
    ]
    log = run([
        "iverilog", "-g2012", "-Wall", "-s",
        "tb_matrixflow_thermal_diffusion_4x3", "-o", str(executable),
        *map(str, sources),
    ])
    if log.strip():
        print(log, end="")


def write_csv(path: Path, history) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("step", "x", "y", "matrixflow_fp4", "reference_fp32"))
        for step, fp4_values, fp32_values in history:
            for index, (fp4_value, fp32_value) in enumerate(zip(fp4_values, fp32_values)):
                writer.writerow((step, index % GRID_W, index // GRID_W,
                                 f"{fp4_value:.8f}", f"{fp32_value:.8f}"))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run 2D heat diffusion on the MatrixFlow 4x3 FP4 CPU/NPU prototype."
    )
    parser.add_argument("--steps", type=int, default=6,
                        help="host-orchestrated 4x3 NPU timesteps (default: 6)")
    parser.add_argument("--hot", type=float, default=12.0,
                        help="initial normalized hotspot temperature, range 0..12")
    parser.add_argument("--csv", type=Path, default=None,
                        help="optional path for per-cell FP4 and FP32 history CSV")
    args = parser.parse_args()
    if args.steps < 1 or args.steps > 32:
        parser.error("--steps must be between 1 and 32")

    matrixflow_state = initial_temperature(hot_value=args.hot)
    fp32_state = list(matrixflow_state)
    history = []
    metrics_history = []

    with tempfile.TemporaryDirectory(prefix="matrixflow-thermal-") as temp:
        td = Path(temp)
        executable = td / "thermal_soc_tb"
        compile_thermal_tb(executable)

        for step_index in range(1, args.steps + 1):
            cases, expected_next = build_step_cases(matrixflow_state)
            vector_file = td / f"thermal_step_{step_index:02d}.txt"
            write_vectors(vector_file, cases)
            output = run(["vvp", str(executable), f"+vectors={vector_file}"])
            rows, metrics = parse_output(output)

            rtl_next = []
            for pe, case in enumerate(cases):
                row = rows[pe]
                if row["accum_q2"] != case.result.accum_q2:
                    raise AssertionError(
                        f"step {step_index} PE{pe}: RTL accumulator {row['accum_q2']} "
                        f"!= Python {case.result.accum_q2}"
                    )
                if row["fp4"] != case.result.fp4_result or row["flags"] != case.result.flags:
                    raise AssertionError(f"step {step_index} PE{pe}: RTL FP4 result/flags differ")
                if row["cpu_word"] != case.result.accum_q2:
                    raise AssertionError(f"step {step_index} PE{pe}: CPU readback differs")
                rtl_next.append(row["accum_q2"] / 4.0)

            if rtl_next != expected_next:
                raise AssertionError(f"step {step_index}: RTL feedback differs from Python oracle")
            if metrics["npu_words"] != 96:
                raise AssertionError(f"step {step_index}: expected 96 NPU RAM word reads")
            if metrics["cpu_writes"] != PE_COUNT:
                raise AssertionError(f"step {step_index}: CPU did not store all twelve results")
            if metrics["cpu_reads"] <= 0 or metrics["contention"] <= 0:
                raise AssertionError(f"step {step_index}: shared RAM traffic/contention missing")
            if metrics["npu_cycles"] <= 0 or metrics["total_cycles"] < metrics["npu_cycles"]:
                raise AssertionError(f"step {step_index}: invalid cycle accounting")

            fp32_state = fp32_step(fp32_state)
            matrixflow_state = rtl_next
            history.append((step_index, list(matrixflow_state), list(fp32_state)))
            metrics_history.append(metrics)
            control_cycles = metrics["total_cycles"] - metrics["npu_cycles"]
            print(
                f"step {step_index:02d}: NPU={metrics['npu_cycles']:5d} cycles, "
                f"CPU/setup/readback={control_cycles:5d}, total={metrics['total_cycles']:5d}, "
                f"max_error={max_abs_error(matrixflow_state, fp32_state):.4f}, "
                f"RMSE={rmse(matrixflow_state, fp32_state):.4f}"
            )

    if args.csv is not None:
        write_csv(args.csv, history)
        print(f"CSV written: {args.csv}")

    last = metrics_history[-1]
    print("\nInitial temperature grid:")
    print(format_grid(initial_temperature(hot_value=args.hot)))
    print("\nFinal MatrixFlow FP4 grid:")
    print(format_grid(matrixflow_state))
    print("\nFinal FP32 reference grid:")
    print(format_grid(fp32_state))
    print(
        "\nPer timestep: 12 cells, 5 active products/cell (60 of 192 PE lanes), "
        "192 input bytes loaded by NPU, 24 result bytes written by CPU, 96 NPU RAM words."
    )
    print(
        f"Final RTL batch: NPU={last['npu_cycles']} cycles; "
        f"CPU/setup/readback={last['total_cycles']-last['npu_cycles']} cycles; "
        f"contention={last['contention']} cycles."
    )
    print(
        "These are RTL simulation cycles, not measured silicon/FPGA time. "
        "Python currently orchestrates each timestep and reseeds shared RAM."
    )


if __name__ == "__main__":
    main()

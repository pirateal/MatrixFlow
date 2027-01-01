#!/usr/bin/env python3
"""Independent, repeatability-checked full-CPU Nangate45 mapping audit."""
from __future__ import annotations

import argparse
import csv
import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

ROOT = Path(__file__).resolve().parents[2]
RTL = ROOT / "von_neumann" / "rtl"
RF_LAYOUTS = (0, 1, 2, 3)
FUSION_MODES = (0, 1)
REPEATS = (1, 2)
RTL_FILES = (
    "von_neumann_shared_memory256x16.v",
    "von_neumann_memory_arbiter.v",
    "von_neumann_cpu_bus_controller.v",
    "von_neumann_cpu16_register_file.v",
    "cla4_cell.v",
    "brent_kung_prefix_adder.v",
    "von_neumann_cpu16_alu.v",
    "von_neumann_cpu16_execution_unit.v",
    "von_neumann_cpu16.v",
)

@dataclass(frozen=True)
class Record:
    rf_layout: int
    fusion: int
    repeat: int
    area: float
    delay_ps: float


def parse_area(text: str) -> float:
    matches = re.findall(
        r"Chip area for module\s+.*?:\s*([0-9]+(?:\.[0-9]+)?(?:[eE][+-]?\d+)?)",
        text,
        re.IGNORECASE,
    )
    if not matches:
        raise ValueError("missing Yosys Liberty chip-area result")
    return float(matches[-1])


def parse_delay(text: str) -> float:
    matches = re.findall(
        r'WireLoad\s*=\s*"none".*?Delay\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*ps',
        text,
        re.IGNORECASE,
    )
    if not matches:
        raise ValueError('missing ABC no-wireload delay result')
    return float(matches[-1])


def configurations() -> set[tuple[int, int]]:
    return {(rf, fusion) for rf in RF_LAYOUTS for fusion in FUSION_MODES}


def validate_repeats(records: Iterable[Record]) -> list[Record]:
    rows = list(records)
    expected = configurations()
    actual = {(row.rf_layout, row.fusion) for row in rows}
    if actual != expected:
        raise ValueError(
            f"configuration set mismatch: missing={sorted(expected-actual)}, "
            f"extra={sorted(actual-expected)}"
        )
    canonical: list[Record] = []
    for rf, fusion in sorted(expected):
        group = sorted(
            (row for row in rows if row.rf_layout == rf and row.fusion == fusion),
            key=lambda row: row.repeat,
        )
        if len(group) != 2 or [row.repeat for row in group] != [1, 2]:
            raise ValueError(f"RF={rf}, fusion={fusion}: require repeats 1 and 2")
        if group[0].area != group[1].area or group[0].delay_ps != group[1].delay_ps:
            raise ValueError(f"RF={rf}, fusion={fusion}: repeat results do not match")
        canonical.append(group[0])
    return canonical


def pareto_frontier(records: Iterable[Record]) -> list[Record]:
    rows = list(records)
    result = []
    for candidate in rows:
        dominated = any(
            other is not candidate
            and other.area <= candidate.area
            and other.delay_ps <= candidate.delay_ps
            and (other.area < candidate.area or other.delay_ps < candidate.delay_ps)
            for other in rows
        )
        if not dominated:
            result.append(candidate)
    return sorted(result, key=lambda row: (row.area, row.delay_ps))


def run_yosys(yosys: str, script: str, log_path: Path) -> str:
    result = subprocess.run(
        [yosys, "-p", script],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
        timeout=900,
    )
    output = result.stdout + "\n" + result.stderr
    log_path.write_text(output, encoding="utf-8")
    if result.returncode:
        raise RuntimeError(
            f"Yosys failed; see {log_path}\n" + "\n".join(output.splitlines()[-50:])
        )
    return output


def mapping_script(liberty: Path, rf: int, fusion: int, timing: bool, constraints: Path) -> str:
    sources = " ".join(str(RTL / name) for name in RTL_FILES)
    constraint_arg = f" -constr {constraints}" if timing else ""
    return (
        f"read_liberty -lib {liberty}; read_verilog {sources}; "
        f"chparam -set RF_LAYOUT {rf} -set ALU_LAYOUT 4 "
        f"-set PIPELINED_FETCH {fusion} von_neumann_cpu16; "
        "hierarchy -top von_neumann_cpu16; proc; flatten; opt; memory; opt; "
        f"techmap; opt; dfflibmap -liberty {liberty}; "
        f"abc -liberty {liberty}{constraint_arg} -D 1000; stat -liberty {liberty}"
    )


def write_reports(
    output_dir: Path,
    raw_records: list[Record],
    records: list[Record],
    liberty: Path,
    yosys_version: str,
) -> None:
    csv_path = output_dir / "cpu_v1_ppa_audit.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["rf_layout", "fetch_fusion", "repeat", "mapped_area", "abc_delay_ps"])
        for row in sorted(raw_records, key=lambda r: (r.rf_layout, r.fusion, r.repeat)):
            writer.writerow([row.rf_layout, row.fusion, row.repeat, row.area, row.delay_ps])

    frontier = pareto_frontier(records)
    min_area = min(records, key=lambda r: r.area)
    min_delay = min(records, key=lambda r: r.delay_ps)
    lines = [
        "# CPU v1 independent Nangate45 PPA audit",
        "",
        f"- Source commit: {os.environ.get('GITHUB_SHA', 'local-run')}",
        f"- Yosys version: {yosys_version}",
        f"- Liberty file: {liberty}",
        "- CPU top: von_neumann_cpu16; ALU_LAYOUT=4",
        "- Sweep: RF_LAYOUT 0–3, fetch fusion off/on",
        "- Repeats: two identical area and timing runs per configuration",
        "",
        "## Results",
        "",
        "| RF layout | Fetch fusion | Mapped area | ABC delay (ps) |",
        "|---:|:---:|---:|---:|",
    ]
    for row in records:
        lines.append(
            f"| {row.rf_layout} | {'on' if row.fusion else 'off'} | "
            f"{row.area:.3f} | {row.delay_ps:.2f} |"
        )
    lines.extend(
        [
            "",
            "## Pareto interpretation",
            "",
            f"- Lowest mapped area: RF_LAYOUT={min_area.rf_layout}, "
            f"fusion={'on' if min_area.fusion else 'off'}, "
            f"area {min_area.area:.3f}, delay {min_area.delay_ps:.2f} ps.",
            f"- Lowest estimated delay: RF_LAYOUT={min_delay.rf_layout}, "
            f"fusion={'on' if min_delay.fusion else 'off'}, "
            f"area {min_delay.area:.3f}, delay {min_delay.delay_ps:.2f} ps.",
            "- Non-dominated points:",
        ]
    )
    for row in frontier:
        lines.append(
            f"  - RF_LAYOUT={row.rf_layout}, fusion={'on' if row.fusion else 'off'}: "
            f"{row.area:.3f} area, {row.delay_ps:.2f} ps."
        )
    lines.extend(
        [
            "",
            "## Method and limits",
            "",
            "The eight configurations were synthesized with the same RTL source set, pinned "
            "Nangate45 typical Liberty, Yosys passes, and ABC delay target (-D 1000). Each "
            "configuration was run twice. The script rejects missing configurations, missing "
            "repeats, duplicate repeat IDs and non-identical area or delay results.",
            "",
            "Area mapping omits the external IO constraint file; timing mapping uses the common "
            "INV_X1 driver and 1.0 fF load constraint. The results are pre-layout Yosys/ABC "
            "technology-mapping estimates, not placed-and-routed STA, FPGA fitting, physical "
            "frequency, power, energy or measured silicon PPA.",
            "",
            "The behavioral 256 × 16-bit unified memory is mapped into standard-cell logic, not "
            "a compiled SRAM macro. Its implementation strongly affects full-CPU area and delay.",
            "",
        ]
    )
    (output_dir / "cpu_v1_ppa_audit.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {csv_path}")
    print(f"Wrote {output_dir / 'cpu_v1_ppa_audit.md'}")


def run_mapping(liberty: Path, output_dir: Path) -> None:
    yosys = shutil.which("yosys")
    if not yosys:
        raise RuntimeError("yosys executable not found")
    liberty = liberty.resolve()
    if not liberty.is_file():
        raise FileNotFoundError(liberty)
    output_dir.mkdir(parents=True, exist_ok=True)
    constraints = output_dir / "FULL_CPU.constr"
    constraints.write_text("set_driving_cell INV_X1\nset_load 1.0\n", encoding="ascii")
    version = subprocess.run([yosys, "-V"], text=True, capture_output=True, check=False).stdout.strip()

    raw: list[Record] = []
    for rf in RF_LAYOUTS:
        for fusion in FUSION_MODES:
            for repeat in REPEATS:
                stem = f"rf_{rf}_fusion_{fusion}_repeat_{repeat}"
                area_text = run_yosys(
                    yosys,
                    mapping_script(liberty, rf, fusion, False, constraints),
                    output_dir / f"{stem}_area.log",
                )
                timing_text = run_yosys(
                    yosys,
                    mapping_script(liberty, rf, fusion, True, constraints),
                    output_dir / f"{stem}_timing.log",
                )
                row = Record(
                    rf_layout=rf,
                    fusion=fusion,
                    repeat=repeat,
                    area=parse_area(area_text),
                    delay_ps=parse_delay(timing_text),
                )
                raw.append(row)
                print(
                    f"RF_LAYOUT={rf} fusion={fusion} repeat={repeat}: "
                    f"area={row.area:.3f}, delay={row.delay_ps:.2f} ps"
                )

    validated = validate_repeats(raw)
    write_reports(output_dir, raw, validated, liberty, version)


def self_test() -> None:
    assert parse_area("Chip area for module 'cpu': 100.250\n") == 100.25
    assert parse_delay('ABC: WireLoad = "none", Delay = 234.50 ps\n') == 234.50

    rows = [
        Record(rf, fusion, repeat, 100.0 + rf + fusion, 200.0 + (3-rf) + (1-fusion))
        for rf, fusion in configurations()
        for repeat in REPEATS
    ]
    assert len(validate_repeats(rows)) == 8
    assert pareto_frontier(validate_repeats(rows))

    try:
        validate_repeats(rows[:-1])
    except ValueError:
        pass
    else:
        raise AssertionError("missing repeat was not rejected")

    changed = list(rows)
    last = changed[-1]
    changed[-1] = Record(last.rf_layout, last.fusion, last.repeat, last.area + 0.01, last.delay_ps)
    try:
        validate_repeats(changed)
    except ValueError:
        pass
    else:
        raise AssertionError("non-identical repeats were not rejected")

    print("PASS: PPA parsers, 8-config set gate, exact-repeat gate and Pareto calculation")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--run-mapping", action="store_true")
    parser.add_argument("--liberty", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("cpu-v1-ppa-audit"))
    args = parser.parse_args()
    if args.self_test:
        self_test()
    if args.run_mapping:
        if args.liberty is None:
            parser.error("--liberty is required with --run-mapping")
        run_mapping(args.liberty, args.output_dir)
    if not args.self_test and not args.run_mapping:
        parser.error("choose --self-test and/or --run-mapping")


if __name__ == "__main__":
    main()

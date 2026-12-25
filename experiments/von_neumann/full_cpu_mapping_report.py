#!/usr/bin/env python3
"""Build a reproducible Pareto report from full-CPU Nangate45 mapping logs."""
from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

AREA_RE = re.compile(r"Chip area for module .*?:\s*([0-9.]+)")
DELAY_RE = re.compile(r'WireLoad = "none".*?Delay =\s*([0-9.]+) ps')


def read_measurement(path: Path) -> tuple[float | None, float | None]:
    text = path.read_text(encoding="utf-8", errors="replace")
    areas = AREA_RE.findall(text)
    delays = DELAY_RE.findall(text)
    if not areas and not delays:
        raise ValueError(f"Missing area and constrained delay in {path}")
    return (
        float(areas[-1]) if areas else None,
        float(delays[-1]) if delays else None,
    )


def collect(log_dir: Path) -> list[dict[str, float | int]]:
    rows = []
    for rf in range(3):
        for fusion in range(2):
            values = {}
            for repeat in (1, 2):
                area, _ = read_measurement(
                    log_dir / f"full_cpu_rf_{rf}_fusion_{fusion}_area_{repeat}.log"
                )
                _, delay = read_measurement(
                    log_dir / f"full_cpu_rf_{rf}_fusion_{fusion}_timing_{repeat}.log"
                )
                if area is None or delay is None:
                    raise ValueError(f"Incomplete area/timing pair for RF={rf}, fusion={fusion}")
                values[repeat] = (area, delay)
            if values[1] != values[2]:
                raise ValueError(
                    f"Non-repeatable map for RF={rf}, fusion={fusion}: "
                    f"{values[1]} != {values[2]}"
                )
            rows.append({
                "rf_layout": rf,
                "fusion": fusion,
                "area": values[1][0],
                "delay_ps": values[1][1],
            })
    return rows

def pareto(rows: list[dict[str, float | int]]) -> list[dict[str, float | int]]:
    result = []
    for candidate in rows:
        dominated = any(
            other is not candidate
            and other["area"] <= candidate["area"]
            and other["delay_ps"] <= candidate["delay_ps"]
            and (other["area"] < candidate["area"] or other["delay_ps"] < candidate["delay_ps"])
            for other in rows
        )
        if not dominated:
            result.append(candidate)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--log-dir", type=Path, default=Path("/tmp"))
    parser.add_argument("--output-dir", type=Path, default=Path("full-cpu-report"))
    args = parser.parse_args()
    rows = collect(args.log_dir)
    frontier = pareto(rows)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "full-cpu-mappings.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["rf_layout", "fusion", "area", "delay_ps"])
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        "# Full unified-memory CPU mapping report",
        "",
        "Nangate45 Yosys/ABC estimates for the complete 256x16 unified-memory CPU.",
        "Area is library cell area; delay is constrained ABC mapping delay, not placed-and-routed STA.",
        "Every configuration was mapped twice and exact repeat equality was required.",
        "",
        "| RF layout | Fused fetch | Area | Delay (ps) | Pareto |",
        "|---:|:---:|---:|---:|:---:|",
    ]
    for row in rows:
        is_frontier = row in frontier
        lines.append(
            f"| {row['rf_layout']} | {'yes' if row['fusion'] else 'no'} | "
            f"{row['area']:.3f} | {row['delay_ps']:.2f} | {'yes' if is_frontier else ''} |"
        )
    lines.extend(["", "## Pareto frontier", ""])
    for row in frontier:
        lines.append(
            f"- RF layout {row['rf_layout']}, fused fetch {'on' if row['fusion'] else 'off'}: "
            f"area {row['area']:.3f}, delay {row['delay_ps']:.2f} ps."
        )
    (args.output_dir / "full-cpu-mappings.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"PASS: {len(rows)} full-CPU configurations, two exact repeats each; {len(frontier)} Pareto candidates")


if __name__ == "__main__":
    main()

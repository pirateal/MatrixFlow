#!/usr/bin/env python3
"""Build a reproducible Pareto report from full-CPU Nangate45 mapping logs."""
from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

AREA_RE = re.compile(r"Chip area for module .*?:\s*([0-9.]+)")
DELAY_RE = re.compile(r'WireLoad = "none".*?Delay =\s*([0-9.]+) ps')


def read_measurement(path: Path) -> tuple[float, float]:
    text = path.read_text(encoding="utf-8", errors="replace")
    areas = AREA_RE.findall(text)
    delays = DELAY_RE.findall(text)
    if not areas or not delays:
        raise ValueError(f"Missing area or constrained delay in {path}")
    return float(areas[-1]), float(delays[-1])


def collect(log_dir: Path) -> list[dict[str, float | int]]:
    rows = []
    for rf in range(3):
        for fusion in range(2):
            measurements = [
                read_measurement(log_dir / f"full_cpu_rf_{rf}_fusion_{fusion}_{kind}_{repeat}.log")
                for repeat in (1, 2)
                for kind in ("area", "timing")
            ]
            area_a, _ = measurements[0]
            _, delay_a = measurements[1]
            area_b, _ = measurements[2]
            _, delay_b = measurements[3]
            if (area_a, delay_a) != (area_b, delay_b):
                raise ValueError(
                    f"Non-repeatable map for RF={rf}, fusion={fusion}: "
                    f"{(area_a, delay_a)} != {(area_b, delay_b)}"
                )
            rows.append({
                "rf_layout": rf,
                "fusion": fusion,
                "area": area_a,
                "delay_ps": delay_a,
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

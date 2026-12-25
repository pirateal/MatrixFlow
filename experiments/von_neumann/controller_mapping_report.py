#!/usr/bin/env python3
"""Summarize repeat-checked Nangate45 controller layout mappings.

The workflow produces two Yosys logs per candidate and repeats each mapping.
This tool rejects missing/non-deterministic measurements, then reports the
area-delay Pareto frontier separately for each fetch-fusion mode.
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
from dataclasses import dataclass
from pathlib import Path

AREA_RE = re.compile(r"Chip area for module .*?:\s*([0-9]+(?:\.[0-9]+)?)")
DELAY_RE = re.compile(r'WireLoad\s*=\s*"none".*?Delay\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*ps')


@dataclass(frozen=True)
class Measurement:
    fetch_layout: int
    arbiter_layout: int
    fusion: int
    repeat: int
    area: float
    delay_ps: float


def read_measurement(path: Path, pattern: re.Pattern[str]) -> float:
    if not path.is_file():
        raise ValueError(f"missing mapping log: {path}")
    matches = pattern.findall(path.read_text(encoding="utf-8", errors="replace"))
    if not matches:
        raise ValueError(f"no measurement found in {path}")
    return float(matches[-1])


def collect(log_dir: Path) -> list[Measurement]:
    rows: list[Measurement] = []
    for fetch in range(3):
        for arbiter in range(3):
            for fusion in range(2):
                repeated: list[tuple[float, float]] = []
                for repeat in (1, 2):
                    stem = f"controller_fetch_{fetch}_arbiter_{arbiter}_fusion_{fusion}"
                    area = read_measurement(log_dir / f"{stem}_area_{repeat}.log", AREA_RE)
                    delay = read_measurement(log_dir / f"{stem}_timing_{repeat}.log", DELAY_RE)
                    repeated.append((area, delay))
                    rows.append(Measurement(fetch, arbiter, fusion, repeat, area, delay))
                if repeated[0] != repeated[1]:
                    raise ValueError(
                        f"non-repeatable mapping for fetch={fetch}, arbiter={arbiter}, "
                        f"fusion={fusion}: {repeated}"
                    )
    return rows


def pareto(rows: list[Measurement], fusion: int) -> list[Measurement]:
    candidates = [row for row in rows if row.fusion == fusion and row.repeat == 1]
    return [
        candidate for candidate in candidates
        if not any(
            other.area <= candidate.area
            and other.delay_ps <= candidate.delay_ps
            and (other.area < candidate.area or other.delay_ps < candidate.delay_ps)
            for other in candidates
        )
    ]


def write_report(rows: list[Measurement], output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    csv_path = output / "controller-layout-mappings.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("fetch_layout", "arbiter_layout", "fusion", "repeat", "area", "delay_ps"))
        writer.writerows(
            (r.fetch_layout, r.arbiter_layout, r.fusion, r.repeat, f"{r.area:.6f}", f"{r.delay_ps:.6f}")
            for r in rows
        )

    lines = [
        "# Controller layout mapping report",
        "",
        "Source: repeated Yosys/ABC Nangate45 mappings from the CI run.",
        "Area is the mapped cell area reported by Yosys; delay is ABC's constrained mapping estimate.",
        "This is not placement, routing, or sign-off static timing analysis.",
        "",
        "All 18 configurations were mapped twice and exact repeatability was required.",
        "",
    ]
    for fusion in (0, 1):
        lines += [f"## Fetch fusion = {fusion}", "", "| Fetch layout | Arbiter layout | Area | Delay (ps) |",
                  "|---:|---:|---:|---:|"]
        for r in sorted(pareto(rows, fusion), key=lambda x: (x.area, x.delay_ps)):
            lines.append(f"| {r.fetch_layout} | {r.arbiter_layout} | {r.area:.6f} | {r.delay_ps:.6f} |")
        lines.append("")
    lines += [
        "## Interpretation",
        "",
        "The Pareto frontier retains candidates for which no other measured candidate is both no larger "
        "and no slower. Select among these using the workload's area/timing constraints; do not assume "
        "one layout is universally optimal.",
        "",
    ]
    (output / "controller-layout-mappings.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log-dir", type=Path, default=Path("/tmp"))
    parser.add_argument("--output-dir", type=Path, default=Path("mapping-report"))
    args = parser.parse_args()
    try:
        rows = collect(args.log_dir)
        write_report(rows, args.output_dir)
    except (OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(f"PASS: validated {len(rows)} repeated measurements across 18 configurations")
    print(f"Report: {args.output_dir / 'controller-layout-mappings.md'}")
    print(f"CSV: {args.output_dir / 'controller-layout-mappings.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

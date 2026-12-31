#!/usr/bin/env python3
"""Run the 22 ALU Nangate45 mapping repeats with bounded parallelism."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
import subprocess

LIB = "/tmp/mf-lib/NangateOpenCellLibrary_typical.lib"
RTL = (
    "von_neumann/rtl/cla4_cell.v "
    "von_neumann/rtl/brent_kung_prefix_adder.v "
    "von_neumann/rtl/von_neumann_cpu16_alu_select_compare.v"
)
AREA_RE = re.compile(r"Chip area for module .*?:\s*([0-9.]+)")
DELAY_RE = re.compile(r'WireLoad = "none".*?Delay =\s*([0-9.]+) ps')


def yosys_command(layout: int, selector: int, timing: bool) -> str:
    abc = (
        f"abc -liberty {LIB} -constr /tmp/mf-lib/ALU.constr -D 1000"
        if timing else f"abc -liberty {LIB} -D 1000"
    )
    return (
        f"read_liberty -lib {LIB}; read_verilog {RTL}; "
        f"chparam -set ALU_LAYOUT {layout} -set SELECT_LAYOUT {selector} "
        f"von_neumann_cpu16_alu_select_compare; "
        "hierarchy -top von_neumann_cpu16_alu_select_compare; "
        f"proc; flatten; opt; techmap; opt; {abc}; stat -liberty {LIB}"
    )


def map_one(args: tuple[int, int, int, Path]) -> tuple[int, int, int, str, str]:
    layout, selector, repeat, log_dir = args
    area_path = log_dir / f"area_l{layout}_s{selector}_r{repeat}.log"
    timing_path = log_dir / f"time_l{layout}_s{selector}_r{repeat}.log"
    for timing, path in ((False, area_path), (True, timing_path)):
        with path.open("w", encoding="utf-8") as output:
            subprocess.run(
                ["yosys", "-p", yosys_command(layout, selector, timing)],
                check=True,
                stdout=output,
                stderr=subprocess.STDOUT,
            )
    area_text = area_path.read_text(encoding="utf-8", errors="replace")
    timing_text = timing_path.read_text(encoding="utf-8", errors="replace")
    areas = AREA_RE.findall(area_text)
    delays = DELAY_RE.findall(timing_text)
    if not areas or not delays:
        raise RuntimeError(
            f"Missing area or delay for ALU layout={layout}, selector={selector}, repeat={repeat}"
        )
    return layout, selector, repeat, areas[-1], delays[-1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--log-dir", type=Path, default=Path("/tmp"))
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least one")
    args.log_dir.mkdir(parents=True, exist_ok=True)
    tasks = [
        (layout, selector, repeat, args.log_dir)
        for layout in range(11)
        for selector in range(2)
        for repeat in (1, 2)
    ]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(map_one, tasks))
    grouped: dict[tuple[int, int], dict[int, tuple[str, str]]] = {}
    for layout, selector, repeat, area, delay in results:
        grouped.setdefault((layout, selector), {})[repeat] = (area, delay)
    for (layout, selector), repeats in sorted(grouped.items()):
        if repeats[1] != repeats[2]:
            raise RuntimeError(
                f"Non-repeatable ALU map layout={layout}, selector={selector}: "
                f"{repeats[1]} != {repeats[2]}"
            )
        print(
            f"PASS ALU_LAYOUT={layout} SELECT_LAYOUT={selector} "
            f"area={repeats[1][0]} delay_ps={repeats[1][1]}"
        )
    print(
        f"PASS: all {len(grouped)} ALU combinations produced exact repeatable "
        f"area/timing results using {args.workers} parallel workers"
    )


if __name__ == "__main__":
    main()

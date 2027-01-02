#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    reports = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(args.input_dir.glob("parallel-*-shard-*.json"))
    ]
    if len(reports) != 4:
        raise SystemExit(f"expected four parallel worker reports, found {len(reports)}")

    expected = {(arch, shard) for arch in ("x86_64", "aarch64") for shard in (0, 1)}
    by_identity = {(r["worker"]["arch"], r["worker"]["shard_index"]): r for r in reports}
    if set(by_identity) != expected:
        raise SystemExit(f"worker identity mismatch: {sorted(by_identity)}")

    cross_arch = []
    for shard in (0, 1):
        x86 = by_identity[("x86_64", shard)]
        arm = by_identity[("aarch64", shard)]
        xmap = {(x["dimension"], x["topology"]): x for x in x86["results"]}
        amap = {(x["dimension"], x["topology"]): x for x in arm["results"]}
        matched = set(xmap) == set(amap)
        max_error = 0.0
        if matched:
            for key in xmap:
                left = xmap[key]
                right = amap[key]
                matched = matched and left["shape"] == right["shape"]
                lrows = {(x["tile_size"], x["threads"]): x for x in left["native_parallel"]}
                rrows = {(x["tile_size"], x["threads"]): x for x in right["native_parallel"]}
                matched = matched and set(lrows) == set(rrows)
                for config in lrows:
                    le = lrows[config]["relative_output_error"]
                    re = rrows[config]["relative_output_error"]
                    max_error = max(max_error, le, re)
                    matched = matched and le < 1e-5 and re < 1e-5
        cross_arch.append({
            "shard": shard,
            "x86_machine": x86["worker"]["machine"],
            "arm_machine": arm["worker"]["machine"],
            "configuration_and_parity_match": matched,
            "max_relative_error": max_error,
        })

    aggregates = []
    for dimension in (16384, 65536):
        for topology in ("2d", "4d"):
            items = [
                item for report in reports for item in report["results"]
                if item["dimension"] == dimension and item["topology"] == topology
            ]
            if len(items) != 2:
                raise SystemExit(f"expected two architecture reports for {dimension}/{topology}")
            reference_seconds = sum(x["reference"]["median_seconds"] for x in items) / 2
            rows = []
            for tile in (128, 512, 2048):
                for threads in (1, 2, 4):
                    values = [
                        row for item in items for row in item["native_parallel"]
                        if row["tile_size"] == tile and row["threads"] == threads
                    ]
                    local = sum(x["local_update_one_pass_median_seconds"] for x in values) / len(values)
                    end_to_end = sum(x["end_to_end_two_pass_median_seconds"] for x in values) / len(values)
                    errors = [x["relative_output_error"] for x in values]
                    local_speedups = [x["local_update_speedup_vs_single_thread"] for x in values]
                    end_speedups = [x["end_to_end_speedup_vs_single_thread"] for x in values]
                    rows.append({
                        "tile_size": tile,
                        "threads": threads,
                        "mean_local_update_one_pass_seconds": local,
                        "mean_end_to_end_seconds": end_to_end,
                        "end_to_end_speed_ratio_vs_numpy": reference_seconds / max(end_to_end, 1e-15),
                        "mean_parallel_speedup_local_vs_single_thread": sum(local_speedups) / len(local_speedups),
                        "mean_parallel_speedup_end_to_end_vs_single_thread": sum(end_speedups) / len(end_speedups),
                        "max_relative_output_error": max(errors),
                    })
            aggregates.append({
                "dimension": dimension,
                "topology": topology,
                "shape": items[0]["shape"],
                "reference_median_seconds": reference_seconds,
                "persistent_factor_bytes": items[0]["persistent_factor_bytes"],
                "expanded_mask_pair_bytes": items[0]["expanded_mask_pair_bytes"],
                "configurations": rows,
            })

    summary = {
        "schema": "matrixflow-projection-parallel-tile-aggregate-pil007-v1",
        "worker_count": len(reports),
        "workers": [r["worker"] for r in reports],
        "cross_architecture": cross_arch,
        "all_cross_architecture_parity_checks_passed": all(
            x["configuration_and_parity_match"] for x in cross_arch
        ),
        "results": aggregates,
        "interpretation": [
            "The local-update timing excludes the FFT; end-to-end timing includes two local passes and two NumPy phase-manifold projections.",
            "The C11/OpenMP kernel avoids full-size neighbour masks and per-element index/neighbour arrays.",
            "The end-to-end speed ratio compares native OpenMP local updates plus NumPy FFT projection against the vectorised NumPy full-mask reference.",
            "Local-stage parallel speedup compares one local C pass against one thread at the same tile size; end-to-end parallel speedup also includes both FFT projections.",
            "The experiment uses hosted CPU workers and is not a controlled cross-processor ranking.",
        ],
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "parallel-summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    lines = [
        "# MatrixFlow Projection Intelligence — PIL-007 Parallel Tile Results",
        "",
        f"Four CPU workers completed. Cross-architecture parity checks: **{summary['all_cross_architecture_parity_checks_passed']}**.",
        "",
        "## Local update stage (FFT excluded)",
        "",
        "| Samples | Layout | Tile | Threads | Local update median | Parallel speedup vs 1 thread |",
        "|---:|---|---:|---:|---:|---:|",
    ]
    for item in aggregates:
        for row in item["configurations"]:
            lines.append(
                f"| {item['dimension']:,} | {item['topology']} | {row['tile_size']} | "
                f"{row['threads']} | {row['mean_local_update_one_pass_seconds']:.6f} s | "
                f"{row['mean_parallel_speedup_local_vs_single_thread']:.2f}× |"
            )

    lines += [
        "",
        "## End-to-end local update plus FFT",
        "",
        "| Samples | Layout | Tile | Threads | End-to-end median | Speed ratio vs NumPy reference | End-to-end speedup vs 1 thread | Max relative error |",
        "|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for item in aggregates:
        for row in item["configurations"]:
            lines.append(
                f"| {item['dimension']:,} | {item['topology']} | {row['tile_size']} | "
                f"{row['threads']} | {row['mean_end_to_end_seconds']:.6f} s | "
                f"{row['end_to_end_speed_ratio_vs_numpy']:.2f}× | "
                f"{row['mean_parallel_speedup_end_to_end_vs_single_thread']:.2f}× | "
                f"{row['max_relative_output_error']:.2e} |"
            )
    lines += [
        "",
        "## Interpretation",
        "",
        *[f"- {x}" for x in summary["interpretation"]],
        "",
    ]
    (args.output_dir / "parallel-summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

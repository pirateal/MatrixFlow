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
        for path in sorted(args.input_dir.glob("native-*-shard-*.json"))
    ]
    if len(reports) != 4:
        raise SystemExit(f"expected four native worker reports, found {len(reports)}")

    expected = {(arch, shard) for arch in ("x86_64", "aarch64") for shard in (0, 1)}
    by_identity = {(r["worker"]["arch"], r["worker"]["shard_index"]): r for r in reports}
    if set(by_identity) != expected:
        raise SystemExit(f"worker identity mismatch: {sorted(by_identity)}")

    cross_arch = []
    for shard in (0, 1):
        x86 = by_identity[("x86_64", shard)]
        arm = by_identity[("aarch64", shard)]
        x86_map = {(x["dimension"], x["topology"]): x for x in x86["results"]}
        arm_map = {(x["dimension"], x["topology"]): x for x in arm["results"]}
        matched = set(x86_map) == set(arm_map)
        max_error = 0.0
        if matched:
            for key in x86_map:
                left, right = x86_map[key], arm_map[key]
                matched = matched and left["shape"] == right["shape"]
                lrows = {x["tile_size"]: x for x in left["native_tiles"]}
                rrows = {x["tile_size"]: x for x in right["native_tiles"]}
                matched = matched and set(lrows) == set(rrows)
                for tile_size in lrows:
                    le = lrows[tile_size]["relative_error_vs_reference"]
                    re = rrows[tile_size]["relative_error_vs_reference"]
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
    for dimension in (1024, 4096):
        for topology in ("2d", "4d"):
            items = [
                item for report in reports for item in report["results"]
                if item["dimension"] == dimension and item["topology"] == topology
            ]
            if len(items) != 2:
                raise SystemExit(f"expected two architecture reports for {dimension}/{topology}")
            ref_seconds = sum(x["reference"]["median_seconds"] for x in items) / 2
            factor_bytes = items[0]["reference"]["persistent_factor_bytes"]
            expanded_bytes = items[0]["reference"]["expanded_mask_pair_bytes"]
            tile_rows = []
            for tile_size in (16, 32, 64, 128):
                rows = [
                    row for item in items for row in item["native_tiles"]
                    if row["tile_size"] == tile_size
                ]
                seconds = sum(x["median_seconds"] for x in rows) / len(rows)
                ratio = ref_seconds / max(seconds, 1e-15)
                py_seconds = sum(x["python_tile128_seconds"] for x in rows) / len(rows)
                py_ratio = py_seconds / max(seconds, 1e-15)
                errors = [x["relative_error_vs_reference"] for x in rows]
                tile_rows.append({
                    "tile_size": tile_size,
                    "mean_native_median_seconds": seconds,
                    "speed_ratio_vs_numpy_reference": ratio,
                    "speed_ratio_vs_python_tile128": py_ratio,
                    "max_relative_error": max(errors),
                    "native_dynamic_tile_arrays_bytes": 0,
                    "expanded_mask_pair_bytes_avoided": expanded_bytes,
                })
            aggregates.append({
                "dimension": dimension,
                "topology": topology,
                "shape": items[0]["shape"],
                "persistent_factor_bytes": factor_bytes,
                "expanded_mask_pair_bytes": expanded_bytes,
                "numpy_reference_median_seconds": ref_seconds,
                "tiles": tile_rows,
            })

    summary = {
        "schema": "matrixflow-projection-native-tile-aggregate-pil006-v1",
        "worker_count": len(reports),
        "workers": [r["worker"] for r in reports],
        "cross_architecture": cross_arch,
        "all_cross_architecture_parity_checks_passed": all(
            x["configuration_and_parity_match"] for x in cross_arch
        ),
        "results": aggregates,
        "interpretation": [
            "The C11 kernel calculates factorised neighbour coefficients during a sequential tiled pass and does not allocate full-size masks or per-element index/neighbour arrays.",
            "The NumPy phase-manifold FFT remains global and full input/output field buffers remain necessary.",
            "A speed ratio above 1 means native C plus NumPy FFT is faster than the full-mask NumPy reference; below 1 means it is slower.",
            "Timing is a single-runner median comparison and should not be treated as a general CPU architecture ranking.",
            "The scratch result concerns the local C update stage only; FFT workspace and full field buffers are excluded.",
        ],
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "native-summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    lines = [
        "# MatrixFlow Projection Intelligence — PIL-006 Native C Tile Results",
        "",
        f"Four CPU workers completed. Cross-architecture parity checks: **{summary['all_cross_architecture_parity_checks_passed']}**.",
        "",
        "## Native C local update + NumPy phase projection",
        "",
        "| Samples | Layout | Persistent factors | Expanded mask pair | NumPy reference |",
        "|---:|---|---:|---:|---:|",
    ]
    for x in aggregates:
        lines.append(
            f"| {x['dimension']:,} | {x['topology']} | {x['persistent_factor_bytes']:,} B | "
            f"{x['expanded_mask_pair_bytes']:,} B | {x['numpy_reference_median_seconds']:.6f} s |"
        )
    lines += [
        "",
        "## Tile size comparison",
        "",
        "| Samples | Layout | Tile | Native median | Speed vs NumPy | Speed vs Python tile-128 | Max relative error | Full-mask arrays avoided |",
        "|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for x in aggregates:
        for tile in x["tiles"]:
            lines.append(
                f"| {x['dimension']:,} | {x['topology']} | {tile['tile_size']} | "
                f"{tile['mean_native_median_seconds']:.6f} s | "
                f"{tile['speed_ratio_vs_numpy_reference']:.2f}× | "
                f"{tile['speed_ratio_vs_python_tile128']:.2f}× | "
                f"{tile['max_relative_error']:.2e} | {tile['expanded_mask_pair_bytes_avoided']:,} B |"
            )
    lines += [
        "",
        "## Interpretation",
        "",
        *[f"- {x}" for x in summary["interpretation"]],
        "",
    ]
    (args.output_dir / "native-summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

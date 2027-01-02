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
    paths = sorted(args.input_dir.glob("tile-*-shard-*.json"))
    reports = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    if len(reports) != 4:
        raise SystemExit(f"expected four tile worker reports, found {len(reports)}")

    expected = {(arch, shard) for arch in ("x86_64", "aarch64") for shard in (0, 1)}
    by_identity = {(r["worker"]["arch"], r["worker"]["shard_index"]): r for r in reports}
    if set(by_identity) != expected:
        raise SystemExit(f"worker identity mismatch: {sorted(by_identity)}")

    cross_arch = []
    for shard in (0, 1):
        x86 = by_identity[("x86_64", shard)]
        arm = by_identity[("aarch64", shard)]
        left = {(x["topology"], x["dimension"]): x for x in x86["results"]}
        right = {(x["topology"], x["dimension"]): x for x in arm["results"]}
        matched = set(left) == set(right)
        if matched:
            for key in left:
                a, b = left[key], right[key]
                if abs(a["full_mask_reference"]["median_seconds"] - b["full_mask_reference"]["median_seconds"]) < 0:
                    matched = False
                for ar, br in zip(a["tiled"], b["tiled"]):
                    if ar["tile_size"] != br["tile_size"]:
                        matched = False
                    if ar["relative_output_error"] > 1e-6 or br["relative_output_error"] > 1e-6:
                        matched = False
        cross_arch.append({
            "shard": shard,
            "x86_machine": x86["worker"]["machine"],
            "arm_machine": arm["worker"]["machine"],
            "configuration_shapes_match": matched,
        })

    aggregates = []
    for dimension in (1024, 4096):
        for topology in ("2d", "4d"):
            items = [
                item for report in reports for item in report["results"]
                if item["dimension"] == dimension and item["topology"] == topology
            ]
            if len(items) != 2:
                raise SystemExit(f"expected two architecture samples for {dimension}/{topology}")
            reference_seconds = sum(x["full_mask_reference"]["median_seconds"] for x in items) / 2
            tile_rows = []
            for tile_size in (16, 32, 64, 128):
                entries = [
                    row for item in items for row in item["tiled"]
                    if row["tile_size"] == tile_size
                ]
                seconds = sum(x["median_seconds"] for x in entries) / len(entries)
                errors = [x["relative_output_error"] for x in entries]
                scratch = entries[0]["estimated_tile_scratch_bytes"]
                tile_rows.append({
                    "tile_size": tile_size,
                    "mean_median_seconds": seconds,
                    "speed_ratio_vs_full": reference_seconds / max(seconds, 1e-15),
                    "max_relative_output_error": max(errors),
                    "estimated_tile_scratch_bytes": scratch,
                    "temporary_bytes_reduction_vs_expanded_pair": (
                        entries[0]["estimated_tile_scratch_bytes"]
                        and items[0]["full_mask_reference"]["expanded_mask_pair_bytes"]
                        / scratch
                    ),
                })
            aggregates.append({
                "dimension": dimension,
                "topology": topology,
                "shape": items[0]["shape"],
                "association_elements": dimension,
                "persistent_factor_bytes": items[0]["full_mask_reference"]["persistent_factor_bytes"],
                "expanded_mask_pair_bytes": items[0]["full_mask_reference"]["expanded_mask_pair_bytes"],
                "full_mask_reference_median_seconds": reference_seconds,
                "tiles": tile_rows,
            })

    summary = {
        "schema": "matrixflow-projection-tile-aggregate-pil005-v1",
        "worker_count": len(reports),
        "workers": [r["worker"] for r in reports],
        "cross_architecture": cross_arch,
        "all_cross_architecture_shapes_match": all(x["configuration_shapes_match"] for x in cross_arch),
        "results": aggregates,
        "interpretation": [
            "Tiled and full-mask local interaction should produce numerically equivalent outputs within the reported tolerance.",
            "Tile scratch estimates account for tile-sized indices, coefficient vectors and neighbour values; they exclude FFT workspaces and the full input/output field buffers.",
            "The tile kernel avoids persistent or temporary full-size neighbour masks, but phase-manifold projection is still a global FFT.",
            "A speed ratio below 1 means the Python tiled kernel is slower than full vectorised array operations; the memory-traffic and cache-locality result can still guide a compiled C implementation.",
        ],
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "tile-summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    lines = [
        "# MatrixFlow Projection Intelligence — PIL-005 Tiled Kernel Results",
        "",
        f"Four CPU workers completed. Cross-architecture parity checks: **{summary['all_cross_architecture_shapes_match']}**.",
        "",
        "## Full-mask reference and persistent factor storage",
        "",
        "| Samples | Layout | Persistent factors | Expanded mask pair | Full reference median |",
        "|---:|---|---:|---:|---:|",
    ]
    for x in aggregates:
        lines.append(
            f"| {x['dimension']:,} | {x['topology']} | {x['persistent_factor_bytes']:,} B | "
            f"{x['expanded_mask_pair_bytes']:,} B | {x['full_mask_reference_median_seconds']:.6f} s |"
        )
    lines += [
        "",
        "## Tiled kernel performance and temporary storage",
        "",
        "| Samples | Layout | Tile | Median seconds | Speed vs full | Relative output error | Estimated tile scratch | Scratch reduction vs full mask pair |",
        "|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for x in aggregates:
        for tile in x["tiles"]:
            lines.append(
                f"| {x['dimension']:,} | {x['topology']} | {tile['tile_size']} | "
                f"{tile['mean_median_seconds']:.6f} | {tile['speed_ratio_vs_full']:.2f}× | "
                f"{tile['max_relative_output_error']:.2e} | "
                f"{tile['estimated_tile_scratch_bytes']:,} B | "
                f"{tile['temporary_bytes_reduction_vs_expanded_pair']:.1f}× |"
            )
    lines += [
        "",
        "## Interpretation",
        "",
        *[f"- {x}" for x in summary["interpretation"]],
        "",
    ]
    (args.output_dir / "tile-summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

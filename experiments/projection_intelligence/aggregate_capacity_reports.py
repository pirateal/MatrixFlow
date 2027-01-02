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
    paths = sorted(args.input_dir.glob("capacity-*-shard-*.json"))
    reports = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    if len(reports) != 4:
        raise SystemExit(f"expected four capacity worker reports, found {len(reports)}")

    expected = {(arch, shard) for arch in ("x86_64", "aarch64") for shard in (0, 1)}
    by_identity = {(r["worker"]["arch"], r["worker"]["shard_index"]): r for r in reports}
    if set(by_identity) != expected:
        raise SystemExit(f"worker identity mismatch: {sorted(by_identity)}")

    cross_arch = []
    for shard in (0, 1):
        x86 = by_identity[("x86_64", shard)]
        arm = by_identity[("aarch64", shard)]
        def discrete(report: dict) -> list[tuple]:
            return sorted(
                (
                    x["dimension"], x["topology"], x["precision"],
                    x["load"], x["hits"], x["queries"],
                )
                for x in report["results"]
            )
        left, right = discrete(x86), discrete(arm)
        cross_arch.append({
            "shard": shard,
            "x86_64_machine": x86["worker"]["machine"],
            "aarch64_machine": arm["worker"]["machine"],
            "configuration_count": len(left),
            "discrete_recall_results_match": left == right,
        })

    aggregates = []
    dimensions = (256, 1024, 4096, 16384)
    topologies = ("2d", "3d", "4d", "6d")
    precisions = ("2bit", "4bit", "8bit", "full")
    loads = (8, 16, 32, 64)
    for dimension in dimensions:
        for topology in topologies:
            for precision in precisions:
                for load in loads:
                    entries = [
                        item for report in reports for item in report["results"]
                        if item["dimension"] == dimension
                        and item["topology"] == topology
                        and item["precision"] == precision
                        and item["load"] == load
                    ]
                    if len(entries) != 2:
                        raise SystemExit(
                            f"expected two architecture samples for "
                            f"{dimension}/{topology}/{precision}/{load}; got {len(entries)}"
                        )
                    queries = sum(x["queries"] for x in entries)
                    hits = sum(x["hits"] for x in entries)
                    aggregates.append({
                        "dimension": dimension,
                        "topology": topology,
                        "precision": precision,
                        "phase_levels": entries[0]["phase_levels"],
                        "load": load,
                        "hits": hits,
                        "queries": queries,
                        "accuracy": hits / queries,
                        "association_field_bytes": entries[0]["association_field_bytes"],
                        "mean_codebook_bytes": sum(
                            x["key_codebook_bytes"] + x["value_codebook_bytes"]
                            for x in entries
                        ) / len(entries),
                        "mean_total_reported_bytes": sum(
                            x["total_reported_bytes"] for x in entries
                        ) / len(entries),
                        "mean_build_seconds": sum(x["build_seconds"] for x in entries) / len(entries),
                        "mean_query_seconds": sum(x["query_seconds"] for x in entries) / len(entries),
                    })

    # For each field size, summarize recall averaged across layouts and
    # architectures. This makes field-size scaling easy to inspect.
    scale_summary = []
    for dimension in dimensions:
        for precision in precisions:
            for load in loads:
                entries = [
                    item for item in aggregates
                    if item["dimension"] == dimension
                    and item["precision"] == precision
                    and item["load"] == load
                ]
                hits = sum(x["hits"] for x in entries)
                queries = sum(x["queries"] for x in entries)
                scale_summary.append({
                    "dimension": dimension,
                    "precision": precision,
                    "load": load,
                    "accuracy": hits / queries,
                    "topology_count": len(entries),
                    "queries": queries,
                })

    summary = {
        "schema": "matrixflow-projection-capacity-aggregate-pil002-v1",
        "worker_count": len(reports),
        "workers": [r["worker"] for r in reports],
        "cross_architecture": cross_arch,
        "all_cross_architecture_recall_results_match": all(
            x["discrete_recall_results_match"] for x in cross_arch
        ),
        "scale_summary": scale_summary,
        "topology_precision_load_results": aggregates,
        "interpretation": [
            "Each tensor layout at a given size contains exactly the same number of complex samples.",
            "Phase-level quantization is applied to the Fourier phase code before the field is stored as complex64.",
            "The field association trace and the key/value codebooks are reported separately.",
            "The reported complex64 byte counts are actual in-memory NumPy array sizes, not packed 2-bit, 4-bit or 8-bit storage.",
            "The experiment measures synthetic associative recall, not semantic reasoning or physical optical performance.",
        ],
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "capacity-summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    lines = [
        "# MatrixFlow Projection Intelligence — PIL-002 Capacity Results",
        "",
        f"Four CPU workers completed. Exact discrete recall agreement across architecture pairs: **{summary['all_cross_architecture_recall_results_match']}**.",
        "",
        "## Recall by field size, phase precision and load",
        "",
        "Accuracy is aggregated across 2D/3D/4D/6D layouts and both CPU architectures.",
        "",
        "| Samples | Phase encoding | Load | Top-1 accuracy |",
        "|---:|---|---:|---:|",
    ]
    for x in scale_summary:
        lines.append(
            f"| {x['dimension']:,} | {x['precision']} | {x['load']} | {x['accuracy']:.1%} |"
        )
    lines += [
        "",
        "## Detailed layout results",
        "",
        "| Samples | Layout | Phase encoding | Load | Accuracy | Field bytes | Codebook bytes | Build s | Query s |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for x in aggregates:
        lines.append(
            f"| {x['dimension']:,} | {x['topology']} | {x['precision']} | {x['load']} | "
            f"{x['accuracy']:.1%} | {x['association_field_bytes']:,} | "
            f"{x['mean_codebook_bytes']:,.0f} | {x['mean_build_seconds']:.4f} | "
            f"{x['mean_query_seconds']:.4f} |"
        )
    lines += [
        "",
        "## Interpretation and limits",
        "",
        *[f"- {x}" for x in summary["interpretation"]],
        "- Larger fields and different phase resolutions may improve recall, but they also increase bytes and compute; use the detailed table rather than assuming monotonic improvement.",
        "- Equal-volume reshapes are controls for layout; a topology advantage must exceed run-to-run variation and survive meaningful, axis-specific interaction tests.",
        "",
    ]
    (args.output_dir / "capacity-summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

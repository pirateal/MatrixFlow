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
    paths = sorted(args.input_dir.glob("pil004-*-shard-*.json"))
    reports = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    if len(reports) != 4:
        raise SystemExit(f"expected four PIL-004 worker reports, found {len(reports)}")

    expected = {(arch, shard) for arch in ("x86_64", "aarch64") for shard in (0, 1)}
    by_id = {(r["worker"]["arch"], r["worker"]["shard_index"]): r for r in reports}
    if set(by_id) != expected:
        raise SystemExit(f"worker identity mismatch: {sorted(by_id)}")

    def discrete(case: dict) -> tuple:
        partial = tuple(
            (
                x["dropout_fraction"], x["queries"], x["correct_hits"],
                x["accepted_count"], x["accepted_correct_hits"],
            )
            for x in case["partial_observation"]
        )
        paths = tuple(
            (
                length, case["path_summary"][str(length)]["exact_paths"],
                case["path_summary"][str(length)]["correct_hops"],
                case["path_summary"][str(length)]["total_hops"],
            )
            for length in (2, 3, 4)
        )
        conflict = case["conflict_channel"]
        return (
            case["graph_size"], case["topology"],
            case["unique_known"]["correct_hits"],
            case["unique_known"]["accepted_count"],
            case["unknown_queries"]["false_accepts"],
            conflict["conflict_detection_hits"],
            conflict["clean_false_alarms"],
            conflict["heldout_conflicts"],
            conflict["clean_controls"],
            partial,
            paths,
        )

    cross_arch = []
    for shard in (0, 1):
        x86 = by_id[("x86_64", shard)]
        arm = by_id[("aarch64", shard)]
        left = sorted(discrete(c) for c in x86["cases"])
        right = sorted(discrete(c) for c in arm["cases"])
        cross_arch.append({
            "shard": shard,
            "x86_machine": x86["worker"]["machine"],
            "arm_machine": arm["worker"]["machine"],
            "case_count": len(left),
            "discrete_outcomes_match": left == right,
        })

    case_aggregates = []
    for size in (128, 512, 2048):
        for topology in ("2d", "6d"):
            cases = [
                c for report in reports for c in report["cases"]
                if c["graph_size"] == size and c["topology"] == topology
            ]
            if len(cases) != 2:
                raise SystemExit(f"expected two independent seeds for {size}/{topology}; found {len(cases)}")

            unique_queries = sum(x["unique_known"]["queries"] for x in cases)
            known_hits = sum(x["unique_known"]["correct_hits"] for x in cases)
            known_accepted = sum(x["unique_known"]["accepted_count"] for x in cases)
            unknown_queries = sum(x["unknown_queries"]["queries"] for x in cases)
            unknown_false = sum(x["unknown_queries"]["false_accepts"] for x in cases)
            conflict_n = sum(x["conflict_channel"]["heldout_conflicts"] for x in cases)
            conflict_hits = sum(x["conflict_channel"]["conflict_detection_hits"] for x in cases)
            clean_n = sum(x["conflict_channel"]["clean_controls"] for x in cases)
            clean_false = sum(x["conflict_channel"]["clean_false_alarms"] for x in cases)
            codebook_bytes = sum(x["entity_codebook_bytes"] for x in cases) / len(cases)
            association_bytes = sum(x["association_bytes"] for x in cases) / len(cases)
            channel_bytes = sum(x["conflict_channel_bytes"] for x in cases) / len(cases)

            path_summary = {}
            for length in (2, 3, 4):
                count = sum(x["path_summary"][str(length)]["queries"] for x in cases)
                exact = sum(x["path_summary"][str(length)]["exact_paths"] for x in cases)
                hops = sum(x["path_summary"][str(length)]["correct_hops"] for x in cases)
                total_hops = sum(x["path_summary"][str(length)]["total_hops"] for x in cases)
                path_summary[str(length)] = {
                    "queries": count,
                    "exact_paths": exact,
                    "exact_path_accuracy": exact / max(count, 1),
                    "correct_hops": hops,
                    "total_hops": total_hops,
                    "hop_accuracy": hops / max(total_hops, 1),
                }

            partial = []
            for dropout in (0.0, 0.25, 0.50):
                entries = [
                    p for x in cases for p in x["partial_observation"]
                    if p["dropout_fraction"] == dropout
                ]
                q = sum(x["queries"] for x in entries)
                hits = sum(x["correct_hits"] for x in entries)
                accepted = sum(x["accepted_count"] for x in entries)
                accepted_hits = sum(x["accepted_correct_hits"] for x in entries)
                partial.append({
                    "dropout_fraction": dropout,
                    "queries": q,
                    "top1_accuracy": hits / max(q, 1),
                    "coverage": accepted / max(q, 1),
                    "selective_accuracy": accepted_hits / max(accepted, 1),
                })

            case_aggregates.append({
                "graph_size": size,
                "topology": topology,
                "unique_queries": unique_queries,
                "known_top1_accuracy": known_hits / max(unique_queries, 1),
                "known_coverage": known_accepted / max(unique_queries, 1),
                "unknown_queries": unknown_queries,
                "unknown_false_accept_rate": unknown_false / max(unknown_queries, 1),
                "conflict_queries": conflict_n,
                "conflict_detection_recall": conflict_hits / max(conflict_n, 1),
                "clean_controls": clean_n,
                "clean_false_alarm_rate": clean_false / max(clean_n, 1),
                "conflict_balanced_accuracy": 0.5 * (
                    conflict_hits / max(conflict_n, 1)
                    + 1.0 - clean_false / max(clean_n, 1)
                ),
                "partial_observation": partial,
                "path_summary": path_summary,
                "association_bytes": association_bytes,
                "conflict_channel_bytes": channel_bytes,
                "entity_codebook_bytes": codebook_bytes,
                "mean_elapsed_seconds": sum(x["elapsed_seconds"] for x in cases) / len(cases),
            })

    summary = {
        "schema": "matrixflow-projection-conflict-aggregate-pil004-v1",
        "worker_count": len(reports),
        "workers": [r["worker"] for r in reports],
        "cross_architecture": cross_arch,
        "all_cross_architecture_discrete_outcomes_match": all(
            x["discrete_outcomes_match"] for x in cross_arch
        ),
        "case_aggregates": case_aggregates,
        "interpretation": [
            "A separate conflict channel stores a marker for keys with competing target values; a calibrated marker score determines whether the query should abstain.",
            "The normal relation field still superimposes both competing values. The conflict channel does not choose which alternative is true.",
            "Two-, three- and four-hop paths are composed by iteratively decoding each next node. No composite path fact is stored.",
            "Partial-observation tests erase subject-code coordinates; they measure retrieval under missing input, not lossless recovery of arbitrary absent source information.",
            "Unknown subjects are rejected against a supplied graph candidate vocabulary; this is not open-vocabulary inference.",
            "The graph is synthetic and uses one deterministic permutation map per relation. Broader graph structures require further tests.",
        ],
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "pil004-summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    lines = [
        "# MatrixFlow Projection Intelligence — PIL-004 Results",
        "",
        f"Four CPU workers. Paired x86-64/ARM64 discrete outcomes match: **{summary['all_cross_architecture_discrete_outcomes_match']}**.",
        "",
        "## Conflict-aware memory and open-set retrieval",
        "",
        "| Graph | Layout | Known top-1 | Known coverage | Unknown false accept | Conflict recall | Clean false alarm | Balanced conflict accuracy |",
        "|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for x in case_aggregates:
        lines.append(
            f"| {x['graph_size']:,} | {x['topology']} | {x['known_top1_accuracy']:.1%} | "
            f"{x['known_coverage']:.1%} | {x['unknown_false_accept_rate']:.1%} | "
            f"{x['conflict_detection_recall']:.1%} | {x['clean_false_alarm_rate']:.1%} | "
            f"{x['conflict_balanced_accuracy']:.1%} |"
        )
    lines += [
        "",
        "## Multi-hop composition",
        "",
        "| Graph | Layout | Path length | Queries | Exact path accuracy | Per-hop accuracy |",
        "|---:|---|---:|---:|---:|---:|",
    ]
    for x in case_aggregates:
        for length in ("2", "3", "4"):
            p = x["path_summary"][length]
            lines.append(
                f"| {x['graph_size']:,} | {x['topology']} | {length} | {p['queries']} | "
                f"{p['exact_path_accuracy']:.1%} | {p['hop_accuracy']:.1%} |"
            )
    lines += [
        "",
        "## Partial-observation retrieval",
        "",
        "| Graph | Layout | Coordinate dropout | Top-1 accuracy | Coverage | Selective accuracy |",
        "|---:|---|---:|---:|---:|---:|",
    ]
    for x in case_aggregates:
        for p in x["partial_observation"]:
            lines.append(
                f"| {x['graph_size']:,} | {x['topology']} | {p['dropout_fraction']:.0%} | "
                f"{p['top1_accuracy']:.1%} | {p['coverage']:.1%} | {p['selective_accuracy']:.1%} |"
            )
    lines += [
        "",
        "## Memory footprint",
        "",
        "| Graph | Layout | Relation fields | Conflict channel | Entity codebook |",
        "|---:|---|---:|---:|---:|",
    ]
    for x in case_aggregates:
        lines.append(
            f"| {x['graph_size']:,} | {x['topology']} | {x['association_bytes']:,.0f} B | "
            f"{x['conflict_channel_bytes']:,.0f} B | {x['entity_codebook_bytes']:,.0f} B |"
        )
    lines += [
        "",
        "## Interpretation and limitations",
        "",
        *[f"- {x}" for x in summary["interpretation"]],
        "- Two deterministic graph seeds are repeated on x86-64 and ARM64. The four runner reports are not four statistically independent graph samples.",
        "- Thresholds are calibrated on held-out subsets of each generated graph; they are not a universal confidence calibration.",
        "- A 2D/6D layout comparison holds the number of complex samples constant; it compares tensor factorization and butterfly coupling order, not extra information capacity.",
        "",
    ]
    (args.output_dir / "pil004-summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

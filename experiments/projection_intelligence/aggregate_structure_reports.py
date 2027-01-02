#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path


def discrete_signature(report: dict) -> list[tuple]:
    rows = []
    for item in report["results"]:
        rows.append((
            item["dimension"], item["topology"], item["method"],
            item["clean_known_heldout"]["queries"],
            item["clean_known_heldout"]["correct_before_abstention"],
            item["clean_known_heldout"]["accepted"],
            item["clean_known_heldout"]["accepted_correct"],
            item["contradictory_queries"]["queries"],
            item["contradictory_queries"]["abstained"],
            item["unknown_queries"]["queries"],
            item["unknown_queries"]["abstained"],
            tuple(
                (
                    x["noise_sigma"], x["queries"], x["accepted"],
                    x["accepted_correct"], x["abstained"],
                    int(round(x["accuracy_before_abstention"] * x["queries"])),
                )
                for x in item["noisy_known_queries"]
            ),
        ))
    return sorted(rows)


def combine_metric(items: list[dict], key: str) -> dict:
    rows = [x[key] for x in items]
    queries = sum(x["queries"] for x in rows)
    accepted = sum(x["accepted"] for x in rows)
    correct = sum(x.get("correct_before_abstention", 0) for x in rows)
    accepted_correct = sum(x.get("accepted_correct", 0) for x in rows)
    return {
        "queries": queries,
        "accepted": accepted,
        "abstained": queries - accepted,
        "coverage": accepted / max(queries, 1),
        "correct_before_abstention": correct,
        "accuracy_before_abstention": correct / max(queries, 1),
        "accepted_correct": accepted_correct,
        "accepted_accuracy": accepted_correct / max(accepted, 1),
        "median_best_score": sum(x["median_best_score"] for x in rows) / len(rows),
        "median_margin": sum(x["median_margin"] for x in rows) / len(rows),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    paths = sorted(args.input_dir.glob("structure-*-shard-*.json"))
    reports = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    if len(reports) != 4:
        raise SystemExit(f"expected four worker reports, found {len(reports)}")

    expected = {(arch, shard) for arch in ("x86_64", "aarch64") for shard in (0, 1)}
    by_identity = {(r["worker"]["arch"], r["worker"]["shard_index"]): r for r in reports}
    if set(by_identity) != expected:
        raise SystemExit(f"worker identities differ from expected: {sorted(by_identity)}")

    cross_arch = []
    for shard in (0, 1):
        left = by_identity[("x86_64", shard)]
        right = by_identity[("aarch64", shard)]
        cross_arch.append({
            "shard": shard,
            "x86_machine": left["worker"]["machine"],
            "arm_machine": right["worker"]["machine"],
            "discrete_outcomes_match": discrete_signature(left) == discrete_signature(right),
        })

    aggregates = []
    for dimension in (1024, 4096):
        for topology in ("2d", "3d", "4d", "6d"):
            for method in ("global_phase", "axis_local", "axis_local_feedback", "axis_local_factorized"):
                items = [
                    item for report in reports for item in report["results"]
                    if item["dimension"] == dimension
                    and item["topology"] == topology
                    and item["method"] == method
                ]
                if len(items) != 2:
                    raise SystemExit(
                        f"expected x86 and ARM results for {dimension}/{topology}/{method}, got {len(items)}"
                    )
                known = combine_metric(items, "clean_known_heldout")
                contradictory = combine_metric(items, "contradictory_queries")
                unknown = combine_metric(items, "unknown_queries")
                noisy = []
                for sigma in (0.10, 0.25):
                    rows = [
                        entry for item in items for entry in item["noisy_known_queries"]
                        if entry["noise_sigma"] == sigma
                    ]
                    q = sum(x["queries"] for x in rows)
                    accepted = sum(x["accepted"] for x in rows)
                    correct = sum(int(round(x["accuracy_before_abstention"] * x["queries"])) for x in rows)
                    accepted_correct = sum(x["accepted_correct"] for x in rows)
                    noisy.append({
                        "noise_sigma": sigma,
                        "queries": q,
                        "accuracy_before_abstention": correct / max(q, 1),
                        "coverage": accepted / max(q, 1),
                        "accepted_accuracy": accepted_correct / max(accepted, 1),
                        "abstained": q - accepted,
                    })
                aggregates.append({
                    "dimension": dimension,
                    "topology": topology,
                    "tensor_rank": len(items[0]["shape"]),
                    "shape": items[0]["shape"],
                    "method": method,
                    "association_field_bytes": items[0]["association_field_bytes"],
                    "entity_codebook_bytes": items[0]["entity_codebook_bytes"],
                    "local_kernel_bytes": items[0]["local_kernel_bytes"],
                    "fact_count": items[0]["fact_count"],
                    "known_clean": known,
                    "contradictory": contradictory,
                    "unknown": unknown,
                    "noisy": noisy,
                    "calibration": {
                        "mean_best_score_floor": sum(x["confidence_calibration"]["best_score_floor"] for x in items) / 2,
                        "mean_margin_floor": sum(x["confidence_calibration"]["margin_floor"] for x in items) / 2,
                    },
                    "mean_worker_seconds": sum(
                        report["elapsed_seconds"] for report in reports
                        if any(
                            x["dimension"] == dimension and x["topology"] == topology
                            and x["method"] == method for x in report["results"]
                        )
                    ) / 2,
                })

    summary = {
        "schema": "matrixflow-projection-structure-aggregate-pil003-v1",
        "worker_count": len(reports),
        "workers": [r["worker"] for r in reports],
        "cross_architecture": cross_arch,
        "all_cross_architecture_outcomes_match": all(x["discrete_outcomes_match"] for x in cross_arch),
        "results": aggregates,
        "interpretation": [
            "Global phase binding and axis-local three-tap coupling are numerical software models.",
            "The local operator couples neighbours along one selected tensor axis; it is not a physical optical element.",
            "The factorised variant stores per-axis vectors and expands them only during a local feedback step; this trades reduced persistent mask storage for structured coupling capacity.",
            "Unknown and contradictory query rejection rates depend on a confidence threshold calibrated from held-out clean queries.",
            "The candidate vocabulary is supplied to the decoder, so this is closed-vocabulary retrieval with abstention, not unrestricted semantic reasoning.",
            "Equal element counts do not prove an intrinsic advantage for higher tensor rank.",
        ],
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "structure-summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    lines = [
        "# MatrixFlow Projection Intelligence — PIL-003 Results",
        "",
        f"Four CPU workers; cross-architecture discrete outcome agreement: **{summary['all_cross_architecture_outcomes_match']}**.",
        "",
        "## Clean known relations and abstention",
        "",
        "| Samples | Layout | Coupling | Clean accuracy before abstention | Coverage | Accepted accuracy |",
        "|---:|---|---|---:|---:|---:|",
    ]
    for x in aggregates:
        k = x["known_clean"]
        lines.append(
            f"| {x['dimension']:,} | {x['topology']} | {x['method']} | "
            f"{k['accuracy_before_abstention']:.1%} | {k['coverage']:.1%} | {k['accepted_accuracy']:.1%} |"
        )
    lines += [
        "",
        "## Unknown and contradictory query rejection",
        "",
        "| Samples | Layout | Coupling | Unknown rejection | Contradiction rejection |",
        "|---:|---|---|---:|---:|",
    ]
    for x in aggregates:
        lines.append(
            f"| {x['dimension']:,} | {x['topology']} | {x['method']} | "
            f"{x['unknown']['abstained'] / max(x['unknown']['queries'],1):.1%} | "
            f"{x['contradictory']['abstained'] / max(x['contradictory']['queries'],1):.1%} |"
        )
    lines += [
        "",
        "## Noisy known-query performance",
        "",
        "| Samples | Layout | Coupling | Noise σ | Accuracy before abstention | Coverage | Accepted accuracy |",
        "|---:|---|---|---:|---:|---:|---:|",
    ]
    for x in aggregates:
        for n in x["noisy"]:
            lines.append(
                f"| {x['dimension']:,} | {x['topology']} | {x['method']} | {n['noise_sigma']:.2f} | "
                f"{n['accuracy_before_abstention']:.1%} | {n['coverage']:.1%} | {n['accepted_accuracy']:.1%} |"
            )
    lines += [
        "",
        "## Storage and runtime",
        "",
        "| Samples | Layout | Coupling | Field bytes | Entity codebook bytes | Local kernel bytes | Mean worker seconds |",
        "|---:|---|---|---:|---:|---:|---:|",
    ]
    for x in aggregates:
        lines.append(
            f"| {x['dimension']:,} | {x['topology']} | {x['method']} | "
            f"{x['association_field_bytes']:,} | {x['entity_codebook_bytes']:,} | "
            f"{x['local_kernel_bytes']:,} | {x['mean_worker_seconds']:.2f} |"
        )
    lines += [
        "",
        "## Interpretation boundaries",
        "",
        *[f"- {x}" for x in summary["interpretation"]],
        "",
    ]
    (args.output_dir / "structure-summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

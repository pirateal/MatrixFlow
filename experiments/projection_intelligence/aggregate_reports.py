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
    paths = sorted(args.input_dir.glob("projection-*-shard-*.json"))
    reports = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    if len(reports) != 4:
        raise SystemExit(f"expected 4 worker reports, found {len(reports)}")
    identities = {(r["worker"]["arch"], r["worker"]["shard_index"]) for r in reports}
    expected = {(arch, shard) for arch in ("x86_64", "aarch64") for shard in (0, 1)}
    if identities != expected:
        raise SystemExit(f"worker set mismatch: {sorted(identities)}")

    by_identity = {(r["worker"]["arch"], r["worker"]["shard_index"]): r for r in reports}
    comparisons = []
    for shard in (0, 1):
        left = by_identity[("x86_64", shard)]
        right = by_identity[("aarch64", shard)]
        matches = True
        for key in ("association_sweep", "relational_chains"):
            # Compare deterministic, discrete outcomes. Timing and small
            # floating-point differences are architecture-dependent.
            if key == "association_sweep":
                a = [
                    (
                        x["topology"], x["load"], x["holographic"]["hits"],
                        x["dense_matrix"]["hits"],
                        tuple(
                            (
                                n["holographic_raw_hits"],
                                n["holographic_phase_projected_hits"],
                                n["dense_raw_hits"],
                                n["dense_phase_projected_hits"],
                            )
                            for n in x["noise_sweep"]
                        ),
                    )
                    for x in left[key]
                ]
                b = [
                    (
                        x["topology"], x["load"], x["holographic"]["hits"],
                        x["dense_matrix"]["hits"],
                        tuple(
                            (
                                n["holographic_raw_hits"],
                                n["holographic_phase_projected_hits"],
                                n["dense_raw_hits"],
                                n["dense_phase_projected_hits"],
                            )
                            for n in x["noise_sweep"]
                        ),
                    )
                    for x in right[key]
                ]
            else:
                a = [
                    (
                        x["topology"],
                        x["holographic_feedback"]["hop1_hits"],
                        x["holographic_feedback"]["hop2_hits"],
                        x["dense_matrix_baseline"]["hop1_hits"],
                        x["dense_matrix_baseline"]["hop2_hits"],
                    )
                    for x in left[key]
                ]
                b = [
                    (
                        x["topology"],
                        x["holographic_feedback"]["hop1_hits"],
                        x["holographic_feedback"]["hop2_hits"],
                        x["dense_matrix_baseline"]["hop1_hits"],
                        x["dense_matrix_baseline"]["hop2_hits"],
                    )
                    for x in right[key]
                ]
            matches = matches and (a == b)
        comparisons.append({"shard": shard, "x86_arm_discrete_results_match": matches})

    aggregates = []
    for topology in ("2d", "3d", "4d", "6d"):
        for load in (8, 16, 32, 64):
            entries = [
                item for report in reports for item in report["association_sweep"]
                if item["topology"] == topology and item["load"] == load
            ]
            total = sum(item["holographic"]["queries"] for item in entries)
            holo_hits = sum(item["holographic"]["hits"] for item in entries)
            dense_hits = sum(item["dense_matrix"]["hits"] for item in entries)
            holo_bytes = entries[0]["holographic"]["association_bytes"]
            dense_bytes = entries[0]["dense_matrix"]["association_bytes"]
            aggregates.append({
                "topology": topology,
                "load": load,
                "queries": total,
                "holographic_hits": holo_hits,
                "holographic_accuracy": holo_hits / total,
                "dense_hits": dense_hits,
                "dense_accuracy": dense_hits / total,
                "holographic_association_bytes": holo_bytes,
                "dense_association_bytes": dense_bytes,
                "dense_to_holographic_memory_ratio": dense_bytes / holo_bytes,
            })

    noise_aggregates = []
    for topology in ("2d", "3d", "4d", "6d"):
        for load in (8, 16, 32, 64):
            for sigma in (0.25, 0.50):
                entries = [
                    item for report in reports for item in report["association_sweep"]
                    if item["topology"] == topology and item["load"] == load
                ]
                samples = [
                    noise for item in entries for noise in item["noise_sweep"]
                    if noise["noise_sigma"] == sigma
                ]
                total = sum(noise["queries"] for noise in samples)
                noise_aggregates.append({
                    "topology": topology,
                    "load": load,
                    "noise_sigma": sigma,
                    "queries": total,
                    "holographic_raw_accuracy": sum(n["holographic_raw_hits"] for n in samples) / total,
                    "holographic_phase_projected_accuracy": sum(n["holographic_phase_projected_hits"] for n in samples) / total,
                    "dense_raw_accuracy": sum(n["dense_raw_hits"] for n in samples) / total,
                    "dense_phase_projected_accuracy": sum(n["dense_phase_projected_hits"] for n in samples) / total,
                })

    chain_aggregates = []
    for topology in ("2d", "3d", "4d", "6d"):
        entries = [
            item for report in reports for item in report["relational_chains"]
            if item["topology"] == topology
        ]
        total = sum(item["chain_count"] for item in entries)
        chain_aggregates.append({
            "topology": topology,
            "chains": total,
            "holographic_hop1_accuracy": sum(x["holographic_feedback"]["hop1_hits"] for x in entries) / total,
            "holographic_hop2_accuracy": sum(x["holographic_feedback"]["hop2_hits"] for x in entries) / total,
            "dense_hop1_accuracy": sum(x["dense_matrix_baseline"]["hop1_hits"] for x in entries) / total,
            "dense_hop2_accuracy": sum(x["dense_matrix_baseline"]["hop2_hits"] for x in entries) / total,
        })

    summary = {
        "schema": "matrixflow-projection-intelligence-aggregate-v1",
        "worker_count": len(reports),
        "workers": [r["worker"] for r in reports],
        "cross_architecture_comparisons": comparisons,
        "all_cross_architecture_discrete_results_match": all(
            x["x86_arm_discrete_results_match"] for x in comparisons
        ),
        "association_aggregates": aggregates,
        "noise_aggregates": noise_aggregates,
        "relational_chain_aggregates": chain_aggregates,
        "interpretation": [
            "The superposed phase-coded field is a compact approximate associative store; cross-talk increases with load.",
            "The dense outer-product matrix is a much larger comparison baseline and is not a like-for-like memory budget.",
            "The second relational hop reuses the decoded first-hop entity, so it tests a simple projection-feedback chain.",
            "2D/3D/4D/6D labels describe numerical tensor topology, not additional physical memory.",
        ],
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "projection-aggregate.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    lines = [
        "# MatrixFlow Projection Intelligence — Hypercluster Results",
        "",
        f"Workers: {len(reports)} (two x86-64, two ARM64). Cross-architecture discrete result agreement: **{summary['all_cross_architecture_discrete_results_match']}**.",
        "",
        "## Superposed field vs dense associative matrix",
        "",
        "| Topology | Load | Phase field accuracy | Dense matrix accuracy | Field bytes | Dense bytes | Dense/field |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for x in aggregates:
        lines.append(
            f"| {x['topology']} | {x['load']} | {x['holographic_accuracy']:.1%} | "
            f"{x['dense_accuracy']:.1%} | {x['holographic_association_bytes']} | "
            f"{x['dense_association_bytes']} | {x['dense_to_holographic_memory_ratio']:.0f}× |"
        )
    lines += [
        "",
        "## Noisy-cue phase projection",
        "",
        "| Topology | Load | Noise σ | Field raw | Field projected | Dense raw | Dense projected |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for x in noise_aggregates:
        lines.append(
            f"| {x['topology']} | {x['load']} | {x['noise_sigma']:.2f} | "
            f"{x['holographic_raw_accuracy']:.1%} | {x['holographic_phase_projected_accuracy']:.1%} | "
            f"{x['dense_raw_accuracy']:.1%} | {x['dense_phase_projected_accuracy']:.1%} |"
        )
    lines += [
        "",
        "## Two-hop relational feedback",
        "",
        "| Topology | Chains | Field hop 1 | Field hop 2 | Dense hop 1 | Dense hop 2 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for x in chain_aggregates:
        lines.append(
            f"| {x['topology']} | {x['chains']} | {x['holographic_hop1_accuracy']:.1%} | "
            f"{x['holographic_hop2_accuracy']:.1%} | {x['dense_hop1_accuracy']:.1%} | "
            f"{x['dense_hop2_accuracy']:.1%} |"
        )
    lines += [
        "",
        "## Interpretation",
        "",
        *[f"- {x}" for x in summary["interpretation"]],
        "",
        "This is a CPU numerical model inspired by coherent wave operations. It is not a physical photonic computer, optical hardware benchmark, or evidence of general intelligence.",
        "",
    ]
    (args.output_dir / "projection-aggregate.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

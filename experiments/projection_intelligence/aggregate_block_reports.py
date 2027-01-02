#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path


def signature(report: dict) -> list[tuple]:
    result = []
    for item in report["results"]:
        known = item["known_heldout"]
        contradictory = item["contradictory"]
        missing = item["missing"]
        noisy = tuple(
            (
                x["noise_sigma"],
                x["correct_before_abstention"],
                x["accepted"],
                x["accepted_correct"],
            )
            for x in item["noisy_known"]
        )
        result.append((
            item["topology"],
            tuple(item["block_shape"]),
            item["is_global_control"],
            known["correct_before_abstention"],
            known["accepted"],
            known["accepted_correct"],
            contradictory["correct_before_abstention"],
            contradictory["accepted"],
            contradictory["accepted_correct"],
            missing["accepted"],
            noisy,
        ))
    return sorted(result)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    reports = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(args.input_dir.glob("block-*-shard-*.json"))
    ]
    if len(reports) != 4:
        raise SystemExit(f"expected four block worker reports, found {len(reports)}")

    expected = {(arch, shard) for arch in ("x86_64", "aarch64") for shard in (0, 1)}
    by_identity = {(r["worker"]["arch"], r["worker"]["shard_index"]): r for r in reports}
    if set(by_identity) != expected:
        raise SystemExit(f"worker identity mismatch: {sorted(by_identity)}")

    cross_arch = []
    for shard in (0, 1):
        x86 = by_identity[("x86_64", shard)]
        arm = by_identity[("aarch64", shard)]
        cross_arch.append({
            "shard": shard,
            "x86_machine": x86["worker"]["machine"],
            "arm_machine": arm["worker"]["machine"],
            "discrete_outcomes_match": signature(x86) == signature(arm),
        })

    results = []
    for topology in ("2d", "4d"):
        configs = []
        seen = set()
        for report in reports:
            for item in report["results"]:
                if item["topology"] != topology:
                    continue
                key = (topology, tuple(item["block_shape"]), bool(item["is_global_control"]))
                if key not in seen:
                    seen.add(key)
                    configs.append(key)

        for _, block_shape, is_global_control in sorted(configs):
            entries = [
                item for report in reports for item in report["results"]
                if item["topology"] == topology
                and tuple(item["block_shape"]) == block_shape
                and bool(item["is_global_control"]) == is_global_control
            ]
            if len(entries) != 2:
                raise SystemExit(f"expected x86/ARM pair for {topology}/{block_shape}; got {len(entries)}")

            def aggregate_metric(name: str) -> dict:
                rows = [x[name] for x in entries]
                queries = sum(x["queries"] for x in rows)
                accepted = sum(x["accepted"] for x in rows)
                out = {
                    "queries": queries,
                    "accepted": accepted,
                    "abstained": queries - accepted,
                    "coverage": accepted / max(queries, 1),
                    "median_best_score": sum(x["median_best_score"] for x in rows) / len(rows),
                    "median_margin": sum(x["median_margin"] for x in rows) / len(rows),
                }
                if "correct_before_abstention" in rows[0]:
                    correct = sum(x["correct_before_abstention"] for x in rows)
                    accepted_correct = sum(x["accepted_correct"] for x in rows)
                    out.update({
                        "correct_before_abstention": correct,
                        "accuracy_before_abstention": correct / max(queries, 1),
                        "accepted_correct": accepted_correct,
                        "accepted_accuracy": accepted_correct / max(accepted, 1),
                    })
                return out

            noisy = []
            for sigma in (0.10, 0.25):
                rows = [
                    entry for item in entries for entry in item["noisy_known"]
                    if entry["noise_sigma"] == sigma
                ]
                queries = sum(x["queries"] for x in rows)
                accepted = sum(x["accepted"] for x in rows)
                correct = sum(x["correct_before_abstention"] for x in rows)
                accepted_correct = sum(x["accepted_correct"] for x in rows)
                noisy.append({
                    "noise_sigma": sigma,
                    "queries": queries,
                    "accuracy_before_abstention": correct / max(queries, 1),
                    "coverage": accepted / max(queries, 1),
                    "accepted_accuracy": accepted_correct / max(accepted, 1),
                })

            shape = entries[0]["block_shape"]
            field_samples = entries[0]["known_heldout"]["queries"]  # query count, not field size
            results.append({
                "topology": topology,
                "field_shape": [64, 64] if topology == "2d" else [8, 8, 8, 8],
                "field_samples": 4096,
                "block_shape": list(block_shape),
                "block_volume": entries[0]["block_volume"],
                "block_count": 4096 // entries[0]["block_volume"],
                "is_global_control": entries[0]["is_global_control"],
                "fact_count": entries[0]["fact_count"],
                "known_heldout": aggregate_metric("known_heldout"),
                "contradictory": aggregate_metric("contradictory"),
                "missing": aggregate_metric("missing"),
                "noisy_known": noisy,
                "projection_median_seconds": sum(
                    x["projection_median_seconds"] for x in entries
                ) / 2,
                "mean_elapsed_seconds": sum(x["elapsed_seconds"] for x in entries) / 2,
                "mean_calibration_score_floor": sum(
                    x["calibration"]["score_floor"] for x in entries
                ) / 2,
                "mean_calibration_margin_floor": sum(
                    x["calibration"]["margin_floor"] for x in entries
                ) / 2,
            })

    summary = {
        "schema": "matrixflow-projection-block-local-aggregate-pil008-v1",
        "worker_count": len(reports),
        "workers": [r["worker"] for r in reports],
        "cross_architecture": cross_arch,
        "all_cross_architecture_discrete_outcomes_match": all(
            x["discrete_outcomes_match"] for x in cross_arch
        ),
        "results": results,
        "interpretation": [
            "Blockwise FFTs make binding, unbinding and phase projection independent across blocks, but each block still performs a Fourier transform.",
            "The full-block control uses one block spanning the field and should match the global transform mathematically.",
            "Smaller blocks change the information operator and therefore may change retrieval, ambiguity and noise behaviour.",
            "Candidate entities are supplied to the decoder; this remains a synthetic closed-vocabulary relation-retrieval task.",
            "The report measures NumPy CPU execution, not a physical photonic implementation or a general intelligence system.",
        ],
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "block-summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    lines = [
        "# MatrixFlow Projection Intelligence — PIL-008 Block-Local Results",
        "",
        f"Four CPU workers. Cross-architecture discrete outcome agreement: **{summary['all_cross_architecture_discrete_outcomes_match']}**.",
        "",
        "## Retrieval, rejection and projection timing",
        "",
        "| Layout | Mode | Block shape | Block volume | Blocks | Clean accuracy | Clean coverage | Accepted accuracy | Missing rejection | Contradiction rejection | Projection ms |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"
    ]
    for x in results:
        lines.append(
            f"| {x['topology']} | {'global control' if x['is_global_control'] else 'block-local'} | {x['block_shape']} | {x['block_volume']} | {x['block_count']} | "
            f"{x['known_heldout']['accuracy_before_abstention']:.1%} | "
            f"{x['known_heldout']['coverage']:.1%} | "
            f"{x['known_heldout']['accepted_accuracy']:.1%} | "
            f"{x['missing']['abstained'] / max(x['missing']['queries'], 1):.1%} | "
            f"{x['contradictory']['abstained'] / max(x['contradictory']['queries'], 1):.1%} | "
            f"{x['projection_median_seconds'] * 1000:.3f} |"
        )
    lines += [
        "",
        "## Noisy known-query results",
        "",
        "| Layout | Mode | Block shape | Noise σ | Accuracy before abstention | Coverage | Accepted accuracy |",
        "|---|---|---|---:|---:|---:|---:|"
    ]
    for x in results:
        for n in x["noisy_known"]:
            lines.append(
                f"| {x['topology']} | {'global control' if x['is_global_control'] else 'block-local'} | {x['block_shape']} | {n['noise_sigma']:.2f} | "
                f"{n['accuracy_before_abstention']:.1%} | {n['coverage']:.1%} | "
                f"{n['accepted_accuracy']:.1%} |"
            )
    lines += [
        "",
        "## Interpretation",
        "",
        *[f"- {x}" for x in summary["interpretation"]],
        "",
    ]
    (args.output_dir / "block-summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

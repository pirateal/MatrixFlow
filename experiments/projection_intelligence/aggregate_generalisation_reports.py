#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def discrete_signature(report: dict) -> list[tuple]:
    rows = []
    for config in report["results"]:
        for seed in config["validation_seeds"]:
            thresholds = []
            for level in seed["threshold_results"]:
                thresholds.append((
                    level["margin_quantile"],
                    level["clean"]["correct_before_abstention"],
                    level["clean"]["accepted"],
                    level["clean"]["accepted_correct"],
                    level["contradictory"]["abstained"],
                    level["missing"]["abstained"],
                    tuple(
                        (
                            sigma,
                            value["accepted"],
                            value.get("accepted_correct", 0),
                            int(round(value.get("accuracy_before_abstention", 0.0) * value["queries"])),
                        )
                        for sigma, value in sorted(level["noisy"].items())
                    ),
                ))
            rows.append((
                config["topology"],
                config["method"],
                seed["seed"],
                seed["both_conflict_targets_top2_rate"],
                tuple(thresholds),
            ))
    return sorted(rows)


def _mean_std(values: list[float]) -> dict:
    return {
        "mean": float(np.mean(values)) if values else 0.0,
        "std": float(np.std(values)) if values else 0.0,
        "min": float(np.min(values)) if values else 0.0,
        "max": float(np.max(values)) if values else 0.0,
        "trials": len(values),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    reports = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(args.input_dir.glob("generalisation-*-shard-*.json"))
    ]
    if len(reports) != 4:
        raise SystemExit(f"expected four generalisation worker reports, found {len(reports)}")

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
            "topology": x86["results"][0]["topology"],
            "x86_machine": x86["worker"]["machine"],
            "arm_machine": arm["worker"]["machine"],
            "discrete_outcomes_match": discrete_signature(x86) == discrete_signature(arm),
        })

    results = []
    for topology in ("2d", "4d"):
        for method in ("global", "block_local"):
            reports_for_config = [
                report for report in reports
                if any(x["topology"] == topology and x["method"] == method
                       for x in report["results"])
            ]
            if len(reports_for_config) != 2:
                raise SystemExit(
                    f"expected two architecture reports for {topology}/{method}, "
                    f"found {len(reports_for_config)}"
                )
            configs = [
                item for report in reports_for_config for item in report["results"]
                if item["topology"] == topology and item["method"] == method
            ]
            if len(configs) != 2:
                raise SystemExit(f"expected paired architecture config for {topology}/{method}")
            validation_by_seed = {}
            for cfg in configs:
                for seed in cfg["validation_seeds"]:
                    validation_by_seed.setdefault(seed["seed"], []).append(seed)
            if len(validation_by_seed) != 4 or any(len(x) != 2 for x in validation_by_seed.values()):
                raise SystemExit(f"expected 4 validation seeds with x86/ARM pairs for {topology}/{method}")

            seed_summaries = []
            for seed_id, pair in sorted(validation_by_seed.items()):
                # Use one architecture copy for the summary after exact discrete agreement.
                sample = pair[0]
                per_quantile = []
                for q in ("0.1", "0.25", "0.5"):
                    level = next(x for x in sample["threshold_results"]
                                 if abs(x["margin_quantile"] - float(q)) < 1e-9)
                    noisy_summary = {}
                    for sigma, row in level["noisy"].items():
                        noisy_summary[sigma] = {
                            "accuracy_before_abstention": row.get("accuracy_before_abstention", 0.0),
                            "coverage": row["coverage"],
                            "accepted_accuracy": row.get("accepted_accuracy", 0.0),
                        }
                    per_quantile.append({
                        "margin_quantile": float(q),
                        "margin_floor": level["margin_floor"],
                        "clean_accuracy": level["clean"]["accuracy_before_abstention"],
                        "clean_coverage": level["clean"]["coverage"],
                        "clean_accepted_accuracy": level["clean"]["accepted_accuracy"],
                        "contradiction_rejection": (
                            level["contradictory"]["abstained"]
                            / max(level["contradictory"]["queries"], 1)
                        ),
                        "missing_rejection": (
                            level["missing"]["abstained"]
                            / max(level["missing"]["queries"], 1)
                        ),
                        "noisy": noisy_summary,
                    })
                seed_summaries.append({
                    "seed": seed_id,
                    "both_conflict_targets_top2_rate": sample["both_conflict_targets_top2_rate"],
                    "thresholds": per_quantile,
                })

            quantile_summaries = []
            for q in ("0.1", "0.25", "0.5"):
                levels = [
                    next(x for x in seed["thresholds"]
                         if abs(x["margin_quantile"] - float(q)) < 1e-9)
                    for seed in seed_summaries
                ]
                noisy = {}
                for sigma in ("0.1", "0.25"):
                    sigma_rows = [x["noisy"][sigma] for x in levels]
                    noisy[sigma] = {
                        metric: _mean_std([x[metric] for x in sigma_rows])
                        for metric in ("accuracy_before_abstention", "coverage", "accepted_accuracy")
                    }
                quantile_summaries.append({
                    "margin_quantile": float(q),
                    "clean_accuracy": _mean_std([x["clean_accuracy"] for x in levels]),
                    "clean_coverage": _mean_std([x["clean_coverage"] for x in levels]),
                    "clean_accepted_accuracy": _mean_std([x["clean_accepted_accuracy"] for x in levels]),
                    "contradiction_rejection": _mean_std([x["contradiction_rejection"] for x in levels]),
                    "missing_rejection": _mean_std([x["missing_rejection"] for x in levels]),
                    "noisy": noisy,
                })

            all_pair_top2 = [x["both_conflict_targets_top2_rate"] for x in seed_summaries]
            first = configs[0]
            results.append({
                "topology": topology,
                "method": method,
                "field_shape": first["field_shape"],
                "field_samples": first["field_samples"],
                "block_shape": first["block_shape"],
                "block_volume": first["block_volume"],
                "calibration_seed": first["calibration_seed"],
                "validation_seeds": [x["seed"] for x in seed_summaries],
                "calibration_score_floor": first["calibration_thresholds"]["score_floor_q05"],
                "calibration_margin_floors": first["calibration_thresholds"]["margin_floors"],
                "both_conflict_targets_top2_rate": _mean_std(all_pair_top2),
                "quantiles": quantile_summaries,
                "per_seed": seed_summaries,
            })

    summary = {
        "schema": "matrixflow-projection-generalisation-aggregate-pil009-v1",
        "worker_count": len(reports),
        "workers": [r["worker"] for r in reports],
        "cross_architecture": cross_arch,
        "all_cross_architecture_outcomes_match": all(x["discrete_outcomes_match"] for x in cross_arch),
        "results": results,
        "interpretation": [
            "Confidence score and margin thresholds are calibrated on an independent training graph, then frozen for four validation graphs.",
            "The validation graphs use different entity codes, facts and contradiction placements from the calibration graph.",
            "The top-two conflict metric checks whether both stored targets of a contradictory relation appear among the top two candidate entities.",
            "Abstention results depend on the selected calibration quantile; report clean coverage alongside contradiction/missing rejection to expose the trade-off.",
            "The experiment remains a closed-vocabulary synthetic relation benchmark; a candidate set is available to the decoder.",
        ],
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "generalisation-summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    lines = [
        "# MatrixFlow Projection Intelligence — PIL-009 Independent-Seed Results",
        "",
        f"Four CPU workers. Cross-architecture discrete outcome agreement: **{summary['all_cross_architecture_outcomes_match']}**.",
        "",
        "Thresholds were calibrated on a separate training graph and evaluated on four new random graphs. Values below are mean ± standard deviation across the four validation seeds.",
        "",
        "## Clean retrieval and conflict/missing rejection",
        "",
        "| Layout | Method | Margin q | Clean accuracy | Clean coverage | Accepted accuracy | Contradiction rejection | Missing rejection | Both conflict targets in top-2 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for cfg in results:
        for q in cfg["quantiles"]:
            lines.append(
                f"| {cfg['topology']} | {cfg['method']} | {q['margin_quantile']:.2f} | "
                f"{q['clean_accuracy']['mean']:.1%} ± {q['clean_accuracy']['std']:.1%} | "
                f"{q['clean_coverage']['mean']:.1%} ± {q['clean_coverage']['std']:.1%} | "
                f"{q['clean_accepted_accuracy']['mean']:.1%} ± {q['clean_accepted_accuracy']['std']:.1%} | "
                f"{q['contradiction_rejection']['mean']:.1%} ± {q['contradiction_rejection']['std']:.1%} | "
                f"{q['missing_rejection']['mean']:.1%} ± {q['missing_rejection']['std']:.1%} | "
                f"{cfg['both_conflict_targets_top2_rate']['mean']:.1%} ± "
                f"{cfg['both_conflict_targets_top2_rate']['std']:.1%} |"
            )
    lines += [
        "",
        "## Noisy known-query retrieval",
        "",
        "| Layout | Method | Margin q | Noise σ | Accuracy before abstention | Coverage | Accepted accuracy |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for cfg in results:
        for q in cfg["quantiles"]:
            for sigma, metrics in q["noisy"].items():
                lines.append(
                    f"| {cfg['topology']} | {cfg['method']} | {q['margin_quantile']:.2f} | {float(sigma):.2f} | "
                    f"{metrics['accuracy_before_abstention']['mean']:.1%} ± {metrics['accuracy_before_abstention']['std']:.1%} | "
                    f"{metrics['coverage']['mean']:.1%} ± {metrics['coverage']['std']:.1%} | "
                    f"{metrics['accepted_accuracy']['mean']:.1%} ± {metrics['accepted_accuracy']['std']:.1%} |"
                )
    lines += [
        "",
        "## Interpretation",
        "",
        *[f"- {x}" for x in summary["interpretation"]],
        "",
    ]
    (args.output_dir / "generalisation-summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

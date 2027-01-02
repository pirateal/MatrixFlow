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
    paths = sorted(args.input_dir.glob("pil003-*-shard-*.json"))
    reports = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    if len(reports) != 4:
        raise SystemExit(f"expected four PIL-003 worker reports, found {len(reports)}")

    expected = {(arch, shard) for arch in ("x86_64", "aarch64") for shard in (0, 1)}
    by_id = {(r["worker"]["arch"], r["worker"]["shard_index"]): r for r in reports}
    if set(by_id) != expected:
        raise SystemExit(f"worker identity mismatch: {sorted(by_id)}")

    def discrete_case(case: dict) -> tuple:
        return (
            case["topology"], case["mode"],
            case["unique_holdout"]["correct_top1"],
            case["unique_holdout"]["accepted"],
            case["unknown_holdout"]["accepted"],
            case["contradiction_holdout"]["accepted"],
            tuple(
                (
                    item["dropout_fraction"], item["noise_sigma"],
                    item["queries"],
                    round(item["top1_accuracy"], 12),
                    round(item["coverage"], 12),
                )
                for item in case["corruption_sweep"]
            ),
            case["two_hop_feedback"]["hop1_hits"],
            case["two_hop_feedback"]["hop2_hits"],
        )

    cross_arch = []
    for shard in (0, 1):
        x86 = by_id[("x86_64", shard)]
        arm = by_id[("aarch64", shard)]
        left = sorted(discrete_case(c) for c in x86["cases"])
        right = sorted(discrete_case(c) for c in arm["cases"])
        cross_arch.append({
            "shard": shard,
            "x86_machine": x86["worker"]["machine"],
            "arm_machine": arm["worker"]["machine"],
            "case_count": len(left),
            "discrete_outcomes_match": left == right,
        })

    aggregate_cases = []
    for topology in ("2d", "3d", "4d", "6d"):
        for mode in ("global_fft", "local_butterfly"):
            cases = [
                c for r in reports for c in r["cases"]
                if c["topology"] == topology and c["mode"] == mode
            ]
            if len(cases) != 4:
                raise SystemExit(f"expected four samples for {topology}/{mode}; got {len(cases)}")
            def avg(path_parts: tuple[str, ...]) -> float:
                values = []
                for c in cases:
                    value = c
                    for part in path_parts:
                        value = value[part]
                    values.append(float(value))
                return sum(values) / len(values)

            aggregate_cases.append({
                "topology": topology,
                "mode": mode,
                "dimension": cases[0]["dimension"],
                "unique_top1_accuracy": avg(("unique_holdout", "top1_accuracy")),
                "unique_coverage": avg(("unique_holdout", "acceptance_rate")),
                "unique_selective_accuracy": avg(("unique_holdout", "selective_accuracy")),
                "unknown_false_accept_rate": avg(("unknown_holdout", "false_accept_rate")),
                "contradiction_abstention_rate": avg(("contradiction_holdout", "abstention_rate")),
                "calibration_balanced_accuracy": avg(("abstention_calibration", "calibration_balanced_accuracy")),
                "hop1_accuracy": avg(("two_hop_feedback", "hop1_accuracy")),
                "hop2_accuracy": avg(("two_hop_feedback", "hop2_accuracy")),
                "association_bytes": cases[0]["association_bytes"],
                "candidate_codebook_bytes": cases[0]["candidate_codebook_bytes"],
            })

    corruption = []
    for topology in ("2d", "3d", "4d", "6d"):
        for mode in ("global_fft", "local_butterfly"):
            for dropout, noise in (
                (0.0, 0.0), (0.25, 0.0), (0.50, 0.0),
                (0.0, 0.25), (0.0, 0.50), (0.25, 0.25),
                (0.50, 0.25), (0.25, 0.50), (0.50, 0.50),
            ):
                entries = []
                for r in reports:
                    case = next(c for c in r["cases"] if c["topology"] == topology and c["mode"] == mode)
                    entries.append(next(
                        item for item in case["corruption_sweep"]
                        if item["dropout_fraction"] == dropout and item["noise_sigma"] == noise
                    ))
                corruption.append({
                    "topology": topology,
                    "mode": mode,
                    "dropout_fraction": dropout,
                    "noise_sigma": noise,
                    "top1_accuracy": sum(x["top1_accuracy"] for x in entries) / len(entries),
                    "coverage": sum(x["coverage"] for x in entries) / len(entries),
                    "selective_accuracy": sum(x["selective_accuracy"] for x in entries) / len(entries),
                    "mean_top_score": sum(x["mean_top_score"] for x in entries) / len(entries),
                    "mean_margin": sum(x["mean_margin"] for x in entries) / len(entries),
                })

    summary = {
        "schema": "matrixflow-projection-dynamics-aggregate-pil003-v1",
        "worker_count": len(reports),
        "workers": [r["worker"] for r in reports],
        "cross_architecture": cross_arch,
        "all_cross_architecture_discrete_outcomes_match": all(
            item["discrete_outcomes_match"] for item in cross_arch
        ),
        "case_aggregates": aggregate_cases,
        "corruption_aggregates": corruption,
        "interpretation": [
            "Global FFT and local butterfly are different unitary coupling operators over equal-size fields.",
            "Local butterfly mixing couples adjacent pairs independently along every tensor axis; it is not an optical propagation simulation.",
            "Open-set rejection uses score and top-two margin thresholds calibrated on a separate query subset.",
            "Unknown-subject rejection is not open-vocabulary generation: the decoder still ranks a supplied object candidate vocabulary.",
            "Contradictory records are represented as two equal-key facts; abstention is measured rather than assumed.",
            "The two-hop test reuses the decoded intermediate entity as the next query.",
        ],
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "pil003-summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    lines = [
        "# MatrixFlow Projection Dynamics — PIL-003 Hypercluster Results",
        "",
        f"Four CPU workers. Cross-architecture discrete outcome agreement: **{summary['all_cross_architecture_discrete_outcomes_match']}**.",
        "",
        "## Global versus local coupling, uncertainty and feedback",
        "",
        "| Topology | Coupling | Known top-1 | Known coverage | Selective accuracy | Unknown false accept | Contradiction abstain | Hop 1 | Hop 2 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for x in aggregate_cases:
        lines.append(
            f"| {x['topology']} | {x['mode']} | {x['unique_top1_accuracy']:.1%} | "
            f"{x['unique_coverage']:.1%} | {x['unique_selective_accuracy']:.1%} | "
            f"{x['unknown_false_accept_rate']:.1%} | {x['contradiction_abstention_rate']:.1%} | "
            f"{x['hop1_accuracy']:.1%} | {x['hop2_accuracy']:.1%} |"
        )
    lines += [
        "",
        "## Missing/noisy cue sweep",
        "",
        "| Topology | Coupling | Feature dropout | Noise σ | Top-1 | Coverage | Selective accuracy |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for x in corruption:
        lines.append(
            f"| {x['topology']} | {x['mode']} | {x['dropout_fraction']:.0%} | "
            f"{x['noise_sigma']:.2f} | {x['top1_accuracy']:.1%} | "
            f"{x['coverage']:.1%} | {x['selective_accuracy']:.1%} |"
        )
    lines += [
        "",
        "## Interpretation boundaries",
        "",
        *[f"- {x}" for x in summary["interpretation"]],
        "- The workload is synthetic and uses 1,024 complex samples per field. It is not a language benchmark or evidence of general reasoning.",
        "- Thresholds are calibrated on a disjoint subset of the same generated memory and candidate distribution; out-of-distribution deployment needs independent calibration.",
        "- Cross-architecture equality is checked for discrete outcomes, not bitwise equality of floating-point arrays or timing.",
        "",
    ]
    (args.output_dir / "pil003-summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

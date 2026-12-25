"""Fail-closed candidate selector for the real-model production batch."""
from __future__ import annotations

import argparse
import json
import math
import os
from collections import defaultdict
from pathlib import Path
from typing import Any

REQUIRED_PROJECTIONS = ("gate_proj", "up_proj", "down_proj")


def load_records(root: Path, experiment_name: str) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    if not root.exists():
        return records
    for path in sorted(root.rglob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(item, dict) and item.get("experiment") == experiment_name:
                records.append(item)
    return records


def _finite(item: dict[str, Any], key: str) -> float | None:
    value = item.get(key)
    if isinstance(value, (int, float)) and math.isfinite(float(value)):
        return float(value)
    return None


def select_candidates(records: list[dict[str, Any]], *, max_output_error: float,
                      min_storage_ratio: float, min_apply_speedup: float) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    rejected: dict[str, int] = defaultdict(int)
    for item in records:
        projection = item.get("projection")
        if projection not in REQUIRED_PROJECTIONS:
            continue
        error = _finite(item, "output_relative_error")
        storage = _finite(item, "storage_ratio")
        speed = _finite(item, "apply_speedup")
        acceptable = (
            error is not None and error <= max_output_error
            and storage is not None and storage >= min_storage_ratio
            and speed is not None and speed >= min_apply_speedup
        )
        if acceptable:
            grouped[str(projection)].append(item)
        else:
            rejected[str(projection)] += 1

    selected: dict[str, dict[str, Any] | None] = {}
    for projection in REQUIRED_PROJECTIONS:
        cases = grouped.get(projection, [])
        if not cases:
            selected[projection] = None
            continue
        best = max(
            cases,
            key=lambda item: (
                _finite(item, "apply_speedup") or 0.0,
                _finite(item, "storage_ratio") or 0.0,
                -(_finite(item, "output_relative_error") or float("inf")),
            ),
        )
        selected[projection] = {
            "rank": best.get("rank"),
            "rank_out": best.get("rank_out"),
            "rank_in": best.get("rank_in"),
            "residual_density": best["residual_density_requested"],
            "output_relative_error": best["output_relative_error"],
            "output_cosine_similarity": best["output_cosine_similarity"],
            "storage_ratio": best["storage_ratio"],
            "apply_speedup": best["apply_speedup"],
            "factor_build_ms": best["factor_build_ms"],
            "residual_extract_ms": best["residual_extract_ms"],
            "source_shape": best["source_shape"],
            "model_revision": best["model_revision"],
            "model_file_sha256": best["model_file_sha256"],
        }

    return {
        "selected_by_projection": selected,
        "eligible_count_by_projection": {p: len(grouped.get(p, [])) for p in REQUIRED_PROJECTIONS},
        "rejected_count_by_projection": {p: rejected.get(p, 0) for p in REQUIRED_PROJECTIONS},
        "all_projections_have_candidate": all(selected[p] is not None for p in REQUIRED_PROJECTIONS),
    }


def build_report(results_dir: Path, *, expected_cases: int, max_output_error: float,
                 min_storage_ratio: float, min_apply_speedup: float,
                 sample_result: str, matrix_result: str,
                 experiment_name: str = "pass41_hf_weight_fp16_factor_int4_residual") -> dict[str, Any]:
    records = load_records(results_dir, experiment_name)
    selection = select_candidates(
        records, max_output_error=max_output_error,
        min_storage_ratio=min_storage_ratio, min_apply_speedup=min_apply_speedup,
    )
    unique_cases = {
        (str(r.get("projection")), int(r.get("rank", r.get("rank_out", 0))),
         int(r.get("rank_in", 0)), float(r.get("residual_density_requested", -1.0)))
        for r in records
    }
    duplicate_case_count = len(records) - len(unique_cases)
    matrix_complete = (len(records) == expected_cases and len(unique_cases) == expected_cases
                       and duplicate_case_count == 0 and matrix_result == "success")
    sample_complete = sample_result == "success"
    candidate_ready = sample_complete and matrix_complete and selection["all_projections_have_candidate"]
    revisions = sorted({str(r.get("model_revision")) for r in records if r.get("model_revision")})
    hashes = sorted({str(r.get("model_file_sha256")) for r in records if r.get("model_file_sha256")})
    return {
        "experiment": f"{experiment_name}_production_batch_gate",
        "candidate_experiment": experiment_name,
        "unique_matrix_cases": len(unique_cases),
        "duplicate_matrix_cases": duplicate_case_count,
        "status": "candidate-ready" if candidate_ready else "dense-fallback",
        "candidate_ready": candidate_ready,
        "production_deployment_performed": False,
        "dense_fallback_required": not candidate_ready,
        "criteria": {
            "expected_matrix_cases": expected_cases,
            "observed_matrix_cases": len(records),
            "sample_job_result": sample_result,
            "matrix_job_result": matrix_result,
            "maximum_output_relative_error": max_output_error,
            "minimum_storage_ratio": min_storage_ratio,
            "minimum_apply_speedup": min_apply_speedup,
            "required_projections": list(REQUIRED_PROJECTIONS),
        },
        "model_revisions": revisions,
        "model_file_sha256": hashes,
        **selection,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("hf-results"))
    parser.add_argument("--output-dir", type=Path, default=Path("production-batch"))
    parser.add_argument("--expected-cases", type=int, default=36)
    parser.add_argument("--max-output-error", type=float, default=0.01)
    parser.add_argument("--min-storage-ratio", type=float, default=1.0)
    parser.add_argument("--min-apply-speedup", type=float, default=1.0)
    parser.add_argument("--experiment-name", default="pass41_hf_weight_fp16_factor_int4_residual")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = build_report(
        args.results_dir, expected_cases=args.expected_cases,
        max_output_error=args.max_output_error,
        min_storage_ratio=args.min_storage_ratio,
        min_apply_speedup=args.min_apply_speedup,
        sample_result=os.environ.get("HF_SAMPLE_RESULT", "unknown"),
        matrix_result=os.environ.get("HF_MATRIX_RESULT", "unknown"),
        experiment_name=args.experiment_name,
    )
    (args.output_dir / "production_batch_manifest.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    summary = [
        "# MatrixFlow production batch gate", "",
        f"- **Status:** {report['status']}",
        f"- **Candidate ready:** {report['candidate_ready']}",
        f"- **Dense fallback required:** {report['dense_fallback_required']}",
        f"- **Matrix cases:** {report['criteria']['observed_matrix_cases']} / {report['criteria']['expected_matrix_cases']}",
        f"- **Error limit:** {args.max_output_error:.3%}",
        f"- **Minimum storage ratio:** {args.min_storage_ratio:.2f}x",
        f"- **Minimum apply speedup:** {args.min_apply_speedup:.2f}x", "",
        "## Selected configurations", "",
    ]
    for projection in REQUIRED_PROJECTIONS:
        selected = report["selected_by_projection"][projection]
        if selected is None:
            summary.append(f"- **{projection}:** no configuration passed; retain dense fallback")
        else:
            rank_label = (
                f"outer ranks {selected['rank_out']}/{selected['rank_in']}"
                if selected.get("rank_out") is not None
                else f"rank {selected.get('rank')}"
            )
            summary.append(
                f"- **{projection}:** {rank_label}, residual {selected['residual_density']:.1%}, "
                f"output error {selected['output_relative_error']:.4%}, "
                f"storage {selected['storage_ratio']:.2f}x, apply {selected['apply_speedup']:.2f}x"
            )
    summary += ["", "This gate selects metadata only. It does not deploy, replace production weights, or create a runtime kernel."]
    (args.output_dir / "PRODUCTION_BATCH_REPORT.md").write_text("\n".join(summary) + "\n", encoding="utf-8")
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()

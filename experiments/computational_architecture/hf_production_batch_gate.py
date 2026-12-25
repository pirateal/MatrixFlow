"""Fail-closed selectors for independent real-model weight experiments."""
from __future__ import annotations

import argparse
import json
import math
import os
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

REQUIRED_PROJECTIONS = ("gate_proj", "up_proj", "down_proj")
SUPPORTED_EXPERIMENTS = {
    "pass41_hf_weight_fp16_factor_int4_residual": "global-low-rank",
    "pass42_hf_weight_tucker_4d_int4_residual": "4D-Tucker-cross-lattice",
    "pass43_hf_cross_lattice_shared_local_bases_int4_residual": "shared-local-basis-cross-lattice",
    "pass45_hf_cross_lattice_rank_residual_refinement": "shared-local-basis-high-rank-refinement",
    "pass46_smollm2_activation_conditioned_input_subspace": "activation-conditioned-input-subspace",
    "pass47_smollm2_activation_weighted_output_svd": "activation-weighted-output-svd",
    "pass48_smollm2_output_block_weighted_svd": "output-block-activation-weighted-svd",
    "pass49_smollm2_balanced_activation_weighted_output_svd": "balanced-activation-weighted-output-svd",
}
COMBINED_EXPERIMENTS = {
    "pass41_hf_weight_fp16_factor_int4_residual": 36,
    "pass43_hf_cross_lattice_shared_local_bases_int4_residual": 54,
    "pass45_hf_cross_lattice_rank_residual_refinement": 36,
    "pass46_smollm2_activation_conditioned_input_subspace": 18,
    "pass47_smollm2_activation_weighted_output_svd": 18,
    "pass48_smollm2_output_block_weighted_svd": 18,
    "pass49_smollm2_balanced_activation_weighted_output_svd": 18,
}


def load_records(root: Path, experiment_name: str | None = None) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    if not root.exists():
        return records
    for path in sorted(root.rglob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(item, dict):
                continue
            name = item.get("experiment")
            if name not in SUPPORTED_EXPERIMENTS:
                continue
            if experiment_name is not None and name != experiment_name:
                continue
            if experiment_name is None and name not in COMBINED_EXPERIMENTS:
                continue
            records.append(item)
    return records


def _finite(item: dict[str, Any], key: str) -> float | None:
    value = item.get(key)
    if isinstance(value, (int, float)) and math.isfinite(float(value)):
        return float(value)
    return None


def _case_key(item: dict[str, Any]) -> tuple[Any, ...]:
    return (
        item.get("experiment"),
        item.get("projection"),
        item.get("rank"),
        item.get("rank_out"),
        item.get("rank_in"),
        item.get("block_size"),
        item.get("output_block_size"),
        float(item.get("residual_density_requested", -1.0)),
    )


def select_candidates(
    records: list[dict[str, Any]], *, max_output_error: float,
    min_storage_ratio: float, min_apply_speedup: float,
) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    rejected: dict[str, int] = defaultdict(int)
    for item in records:
        projection = item.get("projection")
        if projection not in REQUIRED_PROJECTIONS:
            continue
        error = _finite(item, "output_relative_error")
        storage = _finite(item, "storage_ratio")
        speed = _finite(item, "apply_speedup")
        activation_rows = _finite(item, "activation_rows")
        activation_hash = item.get("activation_data_sha256")
        real_activation = (
            item.get("input_distribution") == "smollm2_layer15_forward_activation"
            and activation_rows is not None and activation_rows > 0
            and isinstance(activation_hash, str) and len(activation_hash) == 64
        )
        if item.get("experiment") in {
            "pass46_smollm2_activation_conditioned_input_subspace",
            "pass47_smollm2_activation_weighted_output_svd",
            "pass48_smollm2_output_block_weighted_svd",
            "pass49_smollm2_balanced_activation_weighted_output_svd",
        }:
            train_indices = item.get("train_prompt_indices")
            holdout_indices = item.get("holdout_prompt_indices")
            real_activation = (
                real_activation
                and isinstance(train_indices, list) and bool(train_indices)
                and isinstance(holdout_indices, list) and bool(holdout_indices)
                and all(isinstance(x, int) for x in train_indices + holdout_indices)
                and set(train_indices).isdisjoint(holdout_indices)
                and (_finite(item, "train_activation_rows") or 0) > 0
                and (_finite(item, "holdout_activation_rows") or 0) > 0
            )
            if item.get("experiment") == "pass49_smollm2_balanced_activation_weighted_output_svd":
                expected_train = [i for i in range(40) if i % 5 != 4]
                expected_holdout = [i for i in range(40) if i % 5 == 4]
                real_activation = (
                    real_activation
                    and train_indices == expected_train
                    and holdout_indices == expected_holdout
                    and item.get("train_prompt_count") == 32
                    and item.get("holdout_prompt_count") == 8
                )
        acceptable = (
            real_activation
            and error is not None and error <= max_output_error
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
                (_finite(item, "apply_speedup") or 0.0)
                * (_finite(item, "storage_ratio") or 0.0),
                _finite(item, "apply_speedup") or 0.0,
                -(_finite(item, "output_relative_error") or float("inf")),
            ),
        )
        candidate = {
            "method": SUPPORTED_EXPERIMENTS[best["experiment"]],
            "experiment": best["experiment"],
            "rank": best.get("rank"),
            "rank_out": best.get("rank_out"),
            "rank_in": best.get("rank_in"),
            "output_block_size": best.get("output_block_size"),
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
            "input_distribution": best["input_distribution"],
            "activation_rows": best["activation_rows"],
            "activation_data_sha256": best["activation_data_sha256"],
            "train_prompt_indices": best.get("train_prompt_indices"),
            "holdout_prompt_indices": best.get("holdout_prompt_indices"),
            "train_prompt_count": best.get("train_prompt_count"),
            "holdout_prompt_count": best.get("holdout_prompt_count"),
            "holdout_output_relative_error": best.get("holdout_output_relative_error"),
        }
        if "block_size" in best:
            candidate["block_size"] = best["block_size"]
        if "output_block_size" in best:
            candidate["output_block_size"] = best["output_block_size"]
        selected[projection] = candidate

    return {
        "selected_by_projection": selected,
        "eligible_count_by_projection": {
            p: len(grouped.get(p, [])) for p in REQUIRED_PROJECTIONS
        },
        "rejected_count_by_projection": {
            p: rejected.get(p, 0) for p in REQUIRED_PROJECTIONS
        },
        "all_projections_have_candidate": all(
            selected[p] is not None for p in REQUIRED_PROJECTIONS
        ),
    }


def build_report(
    results_dir: Path, *, expected_cases: int, max_output_error: float,
    min_storage_ratio: float, min_apply_speedup: float,
    sample_result: str, matrix_result: str,
    experiment_name: str | None = None,
    cross_lattice_result: str = "success",
    refinement_result: str = "unknown",
    activation_subspace_result: str = "unknown",
    activation_weighted_svd_result: str = "unknown",
    output_block_svd_result: str = "unknown",
    balanced_activation_result: str = "unknown",
    balanced_activation_svd_result: str = "unknown",
    activation_result: str = "unknown",
) -> dict[str, Any]:
    records = load_records(results_dir, experiment_name)
    selection = select_candidates(
        records, max_output_error=max_output_error,
        min_storage_ratio=min_storage_ratio, min_apply_speedup=min_apply_speedup,
    )
    case_keys = {_case_key(item) for item in records}
    duplicate_count = len(records) - len(case_keys)
    experiment_counts = dict(Counter(str(item.get("experiment")) for item in records))

    if experiment_name is None:
        required_counts = dict(COMBINED_EXPERIMENTS)
        matrix_jobs_ok = (
            matrix_result == "success"
            and cross_lattice_result == "success"
            and refinement_result == "success"
            and activation_subspace_result == "success"
            and activation_weighted_svd_result == "success"
            and output_block_svd_result == "success"
            and balanced_activation_result == "success"
            and balanced_activation_svd_result == "success"
        )
        report_name = "pass41_pass43_pass45_pass46_pass47_pass48_pass49_real_model_production_batch_gate"
    else:
        required_counts = {experiment_name: expected_cases}
        matrix_jobs_ok = matrix_result == "success"
        report_name = f"{experiment_name}_production_batch_gate"

    cases_complete = (
        len(records) == expected_cases
        and len(case_keys) == expected_cases
        and duplicate_count == 0
        and all(experiment_counts.get(name, 0) == count for name, count in required_counts.items())
    )
    sample_complete = sample_result == "success"
    activation_complete = activation_result == "success"
    balanced_activation_required = (
        experiment_name is None
        or experiment_name == "pass49_smollm2_balanced_activation_weighted_output_svd"
    )
    balanced_activation_complete = (
        not balanced_activation_required or balanced_activation_result == "success"
    )
    activation_hashes_by_experiment = {
        name: sorted({
            str(r.get("activation_data_sha256"))
            for r in records
            if r.get("experiment") == name and r.get("activation_data_sha256")
        })
        for name in sorted({str(r.get("experiment")) for r in records})
    }
    activation_hashes = sorted({
        digest for digests in activation_hashes_by_experiment.values()
        for digest in digests
    })
    activation_inputs_valid = (
        bool(records)
        and all(len(digests) == 1 for digests in activation_hashes_by_experiment.values())
        and all(
            r.get("input_distribution") == "smollm2_layer15_forward_activation"
            and _finite(r, "activation_rows") is not None
            and _finite(r, "activation_rows") > 0
            and r.get("activation_data_sha256") in activation_hashes_by_experiment.get(
                str(r.get("experiment")), []
            )
            for r in records
        )
    )
    matrix_complete = cases_complete and matrix_jobs_ok
    candidate_ready = (
        sample_complete and activation_complete and balanced_activation_complete
        and activation_inputs_valid and matrix_complete
        and selection["all_projections_have_candidate"]
    )
    revisions = sorted({
        str(r.get("model_revision")) for r in records if r.get("model_revision")
    })
    hashes = sorted({
        str(r.get("model_file_sha256")) for r in records if r.get("model_file_sha256")
    })
    return {
        "experiment": report_name,
        "candidate_experiment": experiment_name or "pass41+pass43+pass45+pass46+pass47+pass48+pass49",
        "status": "candidate-ready" if candidate_ready else "dense-fallback",
        "candidate_ready": candidate_ready,
        "production_deployment_performed": False,
        "dense_fallback_required": not candidate_ready,
        "unique_matrix_cases": len(case_keys),
        "duplicate_matrix_cases": duplicate_count,
        "case_count_by_experiment": experiment_counts,
        "criteria": {
            "expected_matrix_cases": expected_cases,
            "observed_matrix_cases": len(records),
            "sample_job_result": sample_result,
            "activation_capture_job_result": activation_result,
            "activation_inputs_valid": activation_inputs_valid,
            "activation_archive_sha256": activation_hashes,
            "activation_archive_sha256_by_experiment": activation_hashes_by_experiment,
            "balanced_activation_capture_job_result": balanced_activation_result,
            "balanced_activation_weighted_svd_job_result": balanced_activation_svd_result,
            "matrix_job_result": matrix_result,
            "cross_lattice_job_result": cross_lattice_result if experiment_name is None else "not-applicable",
            "rank_refinement_job_result": refinement_result if experiment_name is None else "not-applicable",
            "activation_subspace_job_result": activation_subspace_result if experiment_name is None else "not-applicable",
            "activation_weighted_svd_job_result": activation_weighted_svd_result if experiment_name is None else "not-applicable",
            "output_block_svd_job_result": output_block_svd_result if experiment_name is None else "not-applicable",
            "required_experiments": required_counts,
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
    parser.add_argument("--expected-cases", type=int, default=90)
    parser.add_argument("--max-output-error", type=float, default=0.01)
    parser.add_argument("--min-storage-ratio", type=float, default=1.0)
    parser.add_argument("--min-apply-speedup", type=float, default=1.0)
    parser.add_argument("--experiment-name", default=None)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = build_report(
        args.results_dir, expected_cases=args.expected_cases,
        max_output_error=args.max_output_error,
        min_storage_ratio=args.min_storage_ratio,
        min_apply_speedup=args.min_apply_speedup,
        sample_result=os.environ.get("HF_SAMPLE_RESULT", "unknown"),
        activation_result=os.environ.get("HF_ACTIVATION_RESULT", "unknown"),
        matrix_result=os.environ.get("HF_MATRIX_RESULT", "unknown"),
        experiment_name=args.experiment_name,
        cross_lattice_result=os.environ.get("HF_CROSS_LATTICE_RESULT", "success"),
        refinement_result=os.environ.get("HF_REFINEMENT_RESULT", "unknown"),
        activation_subspace_result=os.environ.get("HF_SUBSPACE_RESULT", "unknown"),
        activation_weighted_svd_result=os.environ.get("HF_WEIGHTED_SVD_RESULT", "unknown"),
        output_block_svd_result=os.environ.get("HF_OUTPUT_BLOCK_SVD_RESULT", "unknown"),
        balanced_activation_result=os.environ.get("HF_BALANCED_ACTIVATION_RESULT", "unknown"),
        balanced_activation_svd_result=os.environ.get("HF_BALANCED_WEIGHTED_SVD_RESULT", "unknown"),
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
        f"- **Unique cases:** {report['unique_matrix_cases']} (duplicates: {report['duplicate_matrix_cases']})",
        f"- **Activation capture job:** {report['criteria']['activation_capture_job_result']}",
        f"- **Real activation data valid:** {report['criteria']['activation_inputs_valid']}",
        f"- **High-rank refinement job:** {report['criteria']['rank_refinement_job_result']}",
        f"- **Activation-conditioned subspace job:** {report['criteria']['activation_subspace_job_result']}",
        f"- **Activation-weighted SVD job:** {report['criteria']['activation_weighted_svd_job_result']}",
        f"- **Output-block weighted SVD job:** {report['criteria']['output_block_svd_job_result']}",
        f"- **Balanced prompt activation capture:** {report['criteria']['balanced_activation_capture_job_result']}",
        f"- **Pass49 balanced activation-weighted SVD:** {report['criteria']['balanced_activation_weighted_svd_job_result']}",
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
            if selected.get("rank_out") is not None:
                rank_label = f"outer ranks {selected['rank_out']}/{selected['rank_in']}"
            else:
                rank_label = f"rank {selected['rank']}"
            block = f", block {selected['block_size']}" if "block_size" in selected else ""
            if "output_block_size" in selected:
                block += f", output tile {selected['output_block_size']}"
            summary.append(
                f"- **{projection}:** {selected['method']}, {rank_label}{block}, "
                f"residual {selected['residual_density']:.1%}, "
                f"output error {selected['output_relative_error']:.4%}, "
                f"storage {selected['storage_ratio']:.2f}x, apply {selected['apply_speedup']:.2f}x"
            )
    summary += [
        "",
        "This gate selects metadata only. It does not deploy or replace production weights, "
        "serialize final packed weights, or create a native runtime kernel.",
    ]
    (args.output_dir / "PRODUCTION_BATCH_REPORT.md").write_text(
        "\n".join(summary) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()

import json
import tempfile
import unittest
from pathlib import Path

from hf_production_batch_gate import build_report, select_candidates


def record(
    projection, rank, err, storage, speed,
    experiment="pass41_hf_weight_fp16_factor_int4_residual",
):
    return {
        "experiment": experiment,
        "projection": projection,
        "rank": rank,
        "residual_density_requested": 0.01,
        "output_relative_error": err,
        "output_cosine_similarity": 0.999,
        "storage_ratio": storage,
        "apply_speedup": speed,
        "factor_build_ms": 1.0,
        "residual_extract_ms": 0.1,
        "source_shape": [24, 32],
        "model_revision": "a" * 40,
        "model_file_sha256": "b" * 64,
        "input_distribution": "smollm2_layer15_forward_activation",
        "activation_rows": 128,
        "activation_data_sha256": "c" * 64,
        "train_prompt_indices": [0, 1, 2, 3],
        "holdout_prompt_indices": [4, 5],
        "train_prompt_count": 4,
        "holdout_prompt_count": 2,
        "train_activation_rows": 80,
        "holdout_activation_rows": 48,
    }


class ProductionBatchGateTests(unittest.TestCase):
    def test_selects_only_cases_that_meet_all_gates(self):
        cases = [
            record("gate_proj", 8, 0.02, 10.0, 4.0),
            record("gate_proj", 32, 0.005, 4.0, 2.0),
            record("up_proj", 32, 0.004, 3.0, 1.5),
            record("down_proj", 64, 0.003, 2.0, 1.2),
        ]
        selected = select_candidates(
            cases, max_output_error=0.01, min_storage_ratio=1.0, min_apply_speedup=1.0
        )
        self.assertTrue(selected["all_projections_have_candidate"])
        self.assertEqual(selected["selected_by_projection"]["gate_proj"]["rank"], 32)
        self.assertEqual(selected["eligible_count_by_projection"]["gate_proj"], 1)

    def test_pass43_cross_lattice_record_is_eligible_and_retains_block_size(self):
        item = record(
            "gate_proj", 8, 0.004, 5.0, 2.0,
            experiment="pass43_hf_cross_lattice_shared_local_bases_int4_residual",
        )
        item["block_size"] = 96
        selected = select_candidates(
            [item], max_output_error=0.01,
            min_storage_ratio=1.0, min_apply_speedup=1.0,
        )
        picked = selected["selected_by_projection"]["gate_proj"]
        self.assertIsNotNone(picked)
        self.assertEqual(picked["method"], "shared-local-basis-cross-lattice")
        self.assertEqual(picked["block_size"], 96)

    def test_pass42_tucker_record_keeps_unequal_outer_ranks(self):
        item = record(
            "up_proj", 0, 0.004, 5.0, 2.0,
            experiment="pass42_hf_weight_tucker_4d_int4_residual",
        )
        item.pop("rank")
        item["rank_out"] = 32
        item["rank_in"] = 16
        selected = select_candidates(
            [item], max_output_error=0.01,
            min_storage_ratio=1.0, min_apply_speedup=1.0,
        )
        picked = selected["selected_by_projection"]["up_proj"]
        self.assertEqual(picked["method"], "4D-Tucker-cross-lattice")
        self.assertEqual(picked["rank_out"], 32)
        self.assertEqual(picked["rank_in"], 16)

    def test_pass45_high_rank_refinement_is_eligible(self):
        item = record(
            "gate_proj", 48, 0.005, 1.8, 1.3,
            experiment="pass45_hf_cross_lattice_rank_residual_refinement",
        )
        item["block_size"] = 96
        item["residual_density_requested"] = 0.10
        selected = select_candidates(
            [item], max_output_error=0.01,
            min_storage_ratio=1.0, min_apply_speedup=1.0,
        )
        picked = selected["selected_by_projection"]["gate_proj"]
        self.assertIsNotNone(picked)
        self.assertEqual(picked["method"], "shared-local-basis-high-rank-refinement")
        self.assertEqual(picked["rank"], 48)
        self.assertEqual(picked["block_size"], 96)
        self.assertEqual(picked["residual_density"], 0.10)

    def test_missing_projection_fails_closed(self):
        cases = [
            record("gate_proj", 32, 0.005, 4.0, 2.0),
            record("up_proj", 16, 0.005, 2.0, 1.1),
        ]
        selected = select_candidates(
            cases, max_output_error=0.01,
            min_storage_ratio=1.0, min_apply_speedup=1.0,
        )
        self.assertFalse(selected["all_projections_have_candidate"])
        self.assertIsNone(selected["selected_by_projection"]["down_proj"])

    def test_duplicate_cases_do_not_satisfy_complete_sweep(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = []
            for projection in ("gate_proj", "up_proj", "down_proj"):
                for rank in (8, 16, 32, 64):
                    for density in (0.0, 0.01, 0.05):
                        item = record(projection, rank, 0.005, 2.0, 1.2)
                        item["residual_density_requested"] = density
                        rows.append(item)
            rows.append(dict(rows[0]))
            (root / "duplicates.jsonl").write_text(
                "\n".join(json.dumps(x) for x in rows) + "\n", encoding="utf-8"
            )
            report = build_report(
                root, expected_cases=36, max_output_error=0.01,
                min_storage_ratio=1.0, min_apply_speedup=1.0,
                sample_result="success", activation_result="success", matrix_result="success",
                experiment_name="pass41_hf_weight_fp16_factor_int4_residual",
            )
            self.assertFalse(report["candidate_ready"])
            self.assertEqual(report["duplicate_matrix_cases"], 1)
            self.assertEqual(report["unique_matrix_cases"], 36)

    def test_incomplete_sweep_keeps_dense_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "partial.jsonl").write_text(
                json.dumps(record("gate_proj", 32, 0.005, 4.0, 2.0)) + "\n",
                encoding="utf-8",
            )
            report = build_report(
                root, expected_cases=126, max_output_error=0.01,
                min_storage_ratio=1.0, min_apply_speedup=1.0,
                sample_result="success", activation_result="success", matrix_result="success",
            )
            self.assertFalse(report["candidate_ready"])
            self.assertTrue(report["dense_fallback_required"])
            self.assertEqual(report["status"], "dense-fallback")

    def test_failed_high_rank_refinement_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = build_report(
                Path(tmp), expected_cases=126, max_output_error=0.01,
                min_storage_ratio=1.0, min_apply_speedup=1.0,
                sample_result="success", activation_result="success",
                matrix_result="success", cross_lattice_result="success",
                refinement_result="failure",
            )
            self.assertFalse(report["candidate_ready"])
            self.assertTrue(report["dense_fallback_required"])

    def test_failed_cross_lattice_matrix_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            report = build_report(
                root, expected_cases=126, max_output_error=0.01,
                min_storage_ratio=1.0, min_apply_speedup=1.0,
                sample_result="success", activation_result="success", matrix_result="success",
                cross_lattice_result="failure",
                refinement_result="success",
            )
            self.assertFalse(report["candidate_ready"])
            self.assertTrue(report["dense_fallback_required"])



    def test_gaussian_reference_cannot_become_a_candidate(self):
        item = record("gate_proj", 32, 0.001, 4.0, 2.0)
        item["input_distribution"] = "gaussian_reference"
        selected = select_candidates(
            [item], max_output_error=0.01,
            min_storage_ratio=1.0, min_apply_speedup=1.0,
        )
        self.assertFalse(selected["all_projections_have_candidate"])
        self.assertIsNone(selected["selected_by_projection"]["gate_proj"])

    def test_activation_capture_failure_keeps_dense_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = [
                record("gate_proj", 8, 0.001, 2.0, 1.1),
                record("up_proj", 8, 0.001, 2.0, 1.1),
                record("down_proj", 8, 0.001, 2.0, 1.1),
            ]
            (root / "records.jsonl").write_text(
                "\n".join(json.dumps(x) for x in rows) + "\n", encoding="utf-8"
            )
            report = build_report(
                root, expected_cases=3, max_output_error=0.01,
                min_storage_ratio=1.0, min_apply_speedup=1.0,
                sample_result="success", activation_result="failure",
                matrix_result="success",
                experiment_name="pass41_hf_weight_fp16_factor_int4_residual",
            )
            self.assertFalse(report["candidate_ready"])
            self.assertTrue(report["dense_fallback_required"])


    def test_pass46_activation_subspace_requires_disjoint_prompt_holdout(self):
        item = record(
            "gate_proj", 96, 0.007, 2.4, 1.2,
            experiment="pass46_smollm2_activation_conditioned_input_subspace",
        )
        item["residual_density_requested"] = 0.0
        selected = select_candidates(
            [item], max_output_error=0.01,
            min_storage_ratio=1.0, min_apply_speedup=1.0,
        )
        picked = selected["selected_by_projection"]["gate_proj"]
        self.assertIsNotNone(picked)
        self.assertEqual(picked["method"], "activation-conditioned-input-subspace")
        self.assertEqual(picked["rank"], 96)
        self.assertEqual(picked["holdout_prompt_indices"], [4, 5])

        item["holdout_prompt_indices"] = [3, 4]
        rejected = select_candidates(
            [item], max_output_error=0.01,
            min_storage_ratio=1.0, min_apply_speedup=1.0,
        )
        self.assertIsNone(rejected["selected_by_projection"]["gate_proj"])

    def test_complete_198_case_batch_passes_only_with_all_seven_lanes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = []
            projections = ("gate_proj", "up_proj", "down_proj")
            for projection in projections:
                for rank in (8, 16, 32, 64):
                    for density in (0.0, 0.01, 0.05):
                        item = record(projection, rank, 0.005, 2.0, 1.2)
                        item["residual_density_requested"] = density
                        rows.append(item)
                for block in (64, 96):
                    for rank in (4, 8, 16):
                        for density in (0.0, 0.01, 0.05):
                            item = record(
                                projection, rank, 0.005, 2.0, 1.2,
                                experiment="pass43_hf_cross_lattice_shared_local_bases_int4_residual",
                            )
                            item["block_size"] = block
                            item["residual_density_requested"] = density
                            rows.append(item)
                    for rank in (24, 32, 48):
                        for density in (0.05, 0.10):
                            item = record(
                                projection, rank, 0.005, 2.0, 1.2,
                                experiment="pass45_hf_cross_lattice_rank_residual_refinement",
                            )
                            item["block_size"] = block
                            item["residual_density_requested"] = density
                            rows.append(item)
                for rank in (16, 32, 48, 64, 96, 128):
                    item = record(
                        projection, rank, 0.005, 2.0, 1.2,
                        experiment="pass46_smollm2_activation_conditioned_input_subspace",
                    )
                    item["residual_density_requested"] = 0.0
                    rows.append(item)
            for rank in (32, 64, 96, 128, 160, 192):
                for projection in projections:
                    item = record(
                        projection, rank, 0.005, 2.0, 1.2,
                        experiment="pass47_smollm2_activation_weighted_output_svd",
                    )
                    item["residual_density_requested"] = 0.0
                    rows.append(item)
            for projection in projections:
                for output_block_size in (64, 128):
                    for rank in (16, 32, 48):
                        item = record(
                            projection, rank, 0.005, 2.0, 1.2,
                            experiment="pass48_smollm2_output_block_weighted_svd",
                        )
                        item["output_block_size"] = output_block_size
                        item["residual_density_requested"] = 0.0
                        rows.append(item)
            for rank in (64, 96, 128, 192, 256, 320):
                for projection in projections:
                    item = record(
                        projection, rank, 0.005, 2.0, 1.2,
                        experiment="pass49_smollm2_balanced_activation_weighted_output_svd",
                    )
                    item["residual_density_requested"] = 0.0
                    item["activation_data_sha256"] = "d" * 64
                    item["train_prompt_indices"] = [i for i in range(40) if i % 5 != 4]
                    item["holdout_prompt_indices"] = [i for i in range(40) if i % 5 == 4]
                    item["train_prompt_count"] = 32
                    item["holdout_prompt_count"] = 8
                    item["train_activation_rows"] = 820
                    item["holdout_activation_rows"] = 205
                    item["activation_rows"] = 1025
                    rows.append(item)
            self.assertEqual(len(rows), 198)
            (root / "complete.jsonl").write_text(
                "\n".join(json.dumps(x) for x in rows) + "\n",
                encoding="utf-8",
            )
            report = build_report(
                root, expected_cases=198, max_output_error=0.01,
                min_storage_ratio=1.0, min_apply_speedup=1.0,
                sample_result="success", activation_result="success",
                matrix_result="success", cross_lattice_result="success",
                refinement_result="success", activation_subspace_result="success",
                activation_weighted_svd_result="success", output_block_svd_result="success",
                balanced_activation_result="success",
                balanced_activation_svd_result="success",
            )
            self.assertTrue(report["candidate_ready"])
            self.assertEqual(report["unique_matrix_cases"], 198)
            self.assertEqual(
                report["case_count_by_experiment"]["pass46_smollm2_activation_conditioned_input_subspace"],
                18,
            )
            self.assertEqual(
                report["case_count_by_experiment"]["pass47_smollm2_activation_weighted_output_svd"],
                18,
            )
            self.assertEqual(
                report["case_count_by_experiment"]["pass48_smollm2_output_block_weighted_svd"],
                18,
            )
            self.assertEqual(
                report["case_count_by_experiment"]["pass49_smollm2_balanced_activation_weighted_output_svd"],
                18,
            )
            self.assertTrue(report["criteria"]["activation_inputs_valid"])
            self.assertEqual(len(report["criteria"]["activation_archive_sha256_by_experiment"]), 7)

    def test_failed_activation_weighted_svd_lane_fails_combined_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = build_report(
                Path(tmp), expected_cases=144, max_output_error=0.01,
                min_storage_ratio=1.0, min_apply_speedup=1.0,
                sample_result="success", activation_result="success",
                matrix_result="success", cross_lattice_result="success",
                refinement_result="success", activation_subspace_result="success",
                activation_weighted_svd_result="failure",
            )
            self.assertFalse(report["candidate_ready"])
            self.assertTrue(report["dense_fallback_required"])


    def test_pass48_output_block_candidate_retains_tile_size(self):
        item = record(
            "gate_proj", 32, 0.005, 1.8, 1.3,
            experiment="pass48_smollm2_output_block_weighted_svd",
        )
        item["output_block_size"] = 64
        item["train_prompt_indices"] = [0, 1, 2, 3]
        item["holdout_prompt_indices"] = [4, 5]
        item["train_activation_rows"] = 80
        item["holdout_activation_rows"] = 48
        selected = select_candidates(
            [item], max_output_error=0.01,
            min_storage_ratio=1.0, min_apply_speedup=1.0,
        )
        picked = selected["selected_by_projection"]["gate_proj"]
        self.assertEqual(picked["method"], "output-block-activation-weighted-svd")
        self.assertEqual(picked["output_block_size"], 64)

    def test_output_block_size_distinguishes_duplicate_case_keys(self):
        a = record(
            "gate_proj", 32, 0.005, 1.8, 1.3,
            experiment="pass48_smollm2_output_block_weighted_svd",
        )
        b = dict(a)
        a["output_block_size"] = 64
        b["output_block_size"] = 128
        from hf_production_batch_gate import _case_key
        self.assertNotEqual(_case_key(a), _case_key(b))


    def test_pass49_accepts_only_the_balanced_eight_prompt_holdout(self):
        item = record(
            "gate_proj", 192, 0.005, 2.0, 1.2,
            experiment="pass49_smollm2_balanced_activation_weighted_output_svd",
        )
        item["activation_data_sha256"] = "d" * 64
        item["train_prompt_indices"] = [i for i in range(40) if i % 5 != 4]
        item["holdout_prompt_indices"] = [i for i in range(40) if i % 5 == 4]
        item["train_prompt_count"] = 32
        item["holdout_prompt_count"] = 8
        item["train_activation_rows"] = 820
        item["holdout_activation_rows"] = 205
        item["activation_rows"] = 1025
        selected = select_candidates(
            [item], max_output_error=0.01,
            min_storage_ratio=1.0, min_apply_speedup=1.0,
        )
        self.assertIsNotNone(selected["selected_by_projection"]["gate_proj"])
        item["holdout_prompt_indices"] = [4, 9, 14, 19, 24, 29, 34, 38]
        rejected = select_candidates(
            [item], max_output_error=0.01,
            min_storage_ratio=1.0, min_apply_speedup=1.0,
        )
        self.assertIsNone(rejected["selected_by_projection"]["gate_proj"])

    def test_balanced_activation_capture_failure_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = build_report(
                Path(tmp), expected_cases=198, max_output_error=0.01,
                min_storage_ratio=1.0, min_apply_speedup=1.0,
                sample_result="success", activation_result="success",
                matrix_result="success", cross_lattice_result="success",
                refinement_result="success", activation_subspace_result="success",
                activation_weighted_svd_result="success", output_block_svd_result="success",
                balanced_activation_result="failure",
            )
            self.assertFalse(report["candidate_ready"])
            self.assertTrue(report["dense_fallback_required"])

if __name__ == "__main__":
    unittest.main(verbosity=2)

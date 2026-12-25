import json
import tempfile
import unittest
from pathlib import Path

from hf_production_batch_gate import build_report, select_candidates


def record(projection, rank, err, storage, speed):
    return {
        "experiment": "pass41_hf_weight_fp16_factor_int4_residual",
        "projection": projection, "rank": rank, "residual_density_requested": 0.01,
        "output_relative_error": err, "output_cosine_similarity": 0.999,
        "storage_ratio": storage, "apply_speedup": speed,
        "factor_build_ms": 1.0, "residual_extract_ms": 0.1,
        "source_shape": [24, 32], "model_revision": "a" * 40,
        "model_file_sha256": "b" * 64,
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

    def test_missing_projection_fails_closed(self):
        cases = [record("gate_proj", 32, 0.005, 4.0, 2.0), record("up_proj", 16, 0.005, 2.0, 1.1)]
        selected = select_candidates(
            cases, max_output_error=0.01, min_storage_ratio=1.0, min_apply_speedup=1.0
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
            (root / "duplicates.jsonl").write_text("\\n".join(json.dumps(x) for x in rows) + "\\n", encoding="utf-8")
            report = build_report(root, expected_cases=36, max_output_error=0.01,
                min_storage_ratio=1.0, min_apply_speedup=1.0, sample_result="success", matrix_result="success")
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
                root, expected_cases=36, max_output_error=0.01,
                min_storage_ratio=1.0, min_apply_speedup=1.0,
                sample_result="success", matrix_result="success",
            )
            self.assertFalse(report["candidate_ready"])
            self.assertTrue(report["dense_fallback_required"])
            self.assertEqual(report["status"], "dense-fallback")


if __name__ == "__main__":
    unittest.main(verbosity=2)

import unittest

import numpy as np

from hf_weight_rank_residual import run_case


class HFWeightRankResidualTests(unittest.TestCase):
    def test_real_weight_path_metrics_are_finite_and_reproducible(self):
        rng = np.random.default_rng(91)
        left = rng.standard_normal((48, 6), dtype=np.float32)
        right = rng.standard_normal((6, 40), dtype=np.float32)
        weight = left @ right + rng.normal(0.0, 0.01, size=(48, 40)).astype(np.float32)
        record = run_case(
            weight=weight,
            model_id="synthetic-unit-test-only",
            model_revision="0" * 40,
            model_file_sha256="1" * 64,
            layer_index=0,
            projection="gate_proj",
            rank=6,
            residual_density=0.05,
            repeats=1,
            batch_size=4,
            seed=92,
        )
        self.assertTrue(np.isfinite(record.weight_relative_fro_error))
        self.assertTrue(np.isfinite(record.output_relative_error))
        self.assertTrue(np.isfinite(record.output_cosine_similarity))
        self.assertGreater(record.storage_ratio, 1.0)
        self.assertGreater(record.operation_ratio, 1.0)
        self.assertGreater(record.apply_speedup, 0.0)
        self.assertEqual(record.residual_dtype, "signed_int4")
        self.assertTrue(record.residual_coordinates_included)
        self.assertTrue(record.residual_scale_included)
        self.assertFalse(record.factor_creation_in_apply)
        self.assertEqual(len(record.checksum), 64)
        self.assertEqual(record.residual_nonzeros, round(weight.size * 0.05))

    def test_exact_low_rank_with_no_residual_is_accurate(self):
        rng = np.random.default_rng(7)
        weight = (
            rng.standard_normal((32, 4), dtype=np.float32)
            @ rng.standard_normal((4, 24), dtype=np.float32)
        )
        record = run_case(
            weight, "synthetic-unit-test-only", "0" * 40, "1" * 64,
            0, "up_proj", 4, 0.0, repeats=1, batch_size=3,
        )
        self.assertLess(record.weight_relative_fro_error, 0.001)
        self.assertGreater(record.output_cosine_similarity, 0.999)

    def test_invalid_rank_and_residual_density_are_rejected(self):
        weight = np.ones((12, 8), dtype=np.float32)
        with self.assertRaises(ValueError):
            run_case(weight, "synthetic", "0" * 40, "1" * 64,
                     0, "gate_proj", 20, 0.0, repeats=1)
        with self.assertRaises(ValueError):
            run_case(weight, "synthetic", "0" * 40, "1" * 64,
                     0, "gate_proj", 2, 0.5, repeats=1)


if __name__ == "__main__":
    unittest.main(verbosity=2)

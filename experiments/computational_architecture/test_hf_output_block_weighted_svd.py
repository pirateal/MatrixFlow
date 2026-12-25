import unittest
import numpy as np

from hf_output_block_weighted_svd import (
    fit_output_block_factors,
    apply_output_block_factors,
    run_case,
)


class OutputBlockWeightedSVDTests(unittest.TestCase):
    def make_exact_block_family(self):
        rng = np.random.default_rng(48)
        input_width, block_size, groups, rank = 10, 4, 3, 2
        weight = np.zeros((block_size * groups, input_width), dtype=np.float32)
        for group in range(groups):
            left = rng.standard_normal((block_size, rank)).astype(np.float32)
            right = rng.standard_normal((input_width, rank)).astype(np.float32)
            weight[group * block_size:(group + 1) * block_size] = left @ right.T
        train = rng.standard_normal((40, input_width), dtype=np.float32)
        holdout = rng.standard_normal((16, input_width), dtype=np.float32)
        return weight, train, holdout, block_size, rank

    def test_independent_output_tiles_recover_distinct_low_rank_families(self):
        weight, train, holdout, block, rank = self.make_exact_block_family()
        a, b = fit_output_block_factors(weight, train, block, rank)
        approx = apply_output_block_factors(holdout, a, b, weight.shape[0])
        dense = holdout @ weight.T
        error = np.linalg.norm(approx - dense) / np.linalg.norm(dense)
        self.assertLess(error, 1e-5)

    def test_partial_final_tile_preserves_all_output_rows(self):
        weight, train, holdout, block, rank = self.make_exact_block_family()
        weight = weight[:-1]
        a, b = fit_output_block_factors(weight, train, block, rank)
        approx = apply_output_block_factors(holdout, a, b, weight.shape[0])
        self.assertEqual(approx.shape, (holdout.shape[0], weight.shape[0]))
        self.assertTrue(np.isfinite(approx).all())

    def test_run_case_counts_actual_factor_storage_after_fp16_roundtrip(self):
        weight, train, holdout, block, rank = self.make_exact_block_family()
        record = run_case(
            weight, train, holdout,
            model_id="test/model", model_revision="a" * 40,
            model_file_sha256="b" * 64, layer_index=15,
            projection="gate_proj", activation_data_sha256="c" * 64,
            train_prompt_indices=(0, 1, 2), holdout_prompt_indices=(3, 4),
            train_prompt_count=3, holdout_prompt_count=2,
            output_block_size=block, rank=rank,
            repeats=2, batch_size=4,
        )
        self.assertLess(record.holdout_output_relative_error, 1e-3)
        self.assertEqual(record.factor_dtype, "float16")
        self.assertEqual(record.output_block_count, 3)
        self.assertGreater(record.storage_ratio, 1.0)
        self.assertEqual(record.output_relative_error, record.holdout_output_relative_error)

    def test_rejects_rank_larger_than_final_partial_tile(self):
        weight, train, holdout, block, rank = self.make_exact_block_family()
        weight = weight[:-3]  # final tile has one output row
        with self.assertRaisesRegex(ValueError, "final output tile width"):
            fit_output_block_factors(weight, train, block, rank)


if __name__ == "__main__":
    unittest.main(verbosity=2)

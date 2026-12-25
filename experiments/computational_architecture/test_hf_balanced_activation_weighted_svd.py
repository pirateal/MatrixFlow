import unittest
import numpy as np

from hf_balanced_activation_weighted_svd import (
    fit_activation_weighted_factors,
    apply_weighted_factors,
    run_case,
)


class BalancedActivationWeightedSVDTests(unittest.TestCase):
    def make_exact_family(self):
        rng = np.random.default_rng(47)
        input_width, output_width, rank = 10, 7, 3
        input_factor = rng.standard_normal((input_width, rank)).astype(np.float32)
        output_factor = rng.standard_normal((output_width, rank)).astype(np.float32)
        weight = output_factor @ input_factor.T
        train = rng.standard_normal((40, input_width), dtype=np.float32)
        holdout = rng.standard_normal((16, input_width), dtype=np.float32)
        return weight, train, holdout, rank

    def test_weighted_svd_recovers_low_rank_mapping(self):
        weight, train, holdout, rank = self.make_exact_family()
        a, b, _, _ = fit_activation_weighted_factors(weight, train, rank)
        approximate = apply_weighted_factors(holdout, a, b)
        dense = holdout @ weight.T
        error = np.linalg.norm(approximate - dense) / np.linalg.norm(dense)
        self.assertLess(error, 1e-5)

    def test_run_case_records_holdout_accuracy_fp16_storage_and_disjoint_prompts(self):
        weight, train, holdout, rank = self.make_exact_family()
        record = run_case(
            weight, train, holdout,
            model_id="test/model", model_revision="a" * 40,
            model_file_sha256="b" * 64, layer_index=15,
            projection="gate_proj", activation_data_sha256="c" * 64,
            train_prompt_indices=(0, 1, 2), holdout_prompt_indices=(3, 4),
            train_prompt_count=3, holdout_prompt_count=2,
            rank=rank, repeats=2, batch_size=4,
        )
        self.assertLess(record.holdout_output_relative_error, 1e-3)
        self.assertEqual(record.output_relative_error, record.holdout_output_relative_error)
        self.assertEqual(record.factor_dtype, "float16")
        self.assertGreater(record.storage_ratio, 1.0)
        self.assertTrue(set(record.train_prompt_indices).isdisjoint(record.holdout_prompt_indices))

    def test_rejects_overlapping_or_duplicate_prompt_indices(self):
        weight, train, holdout, rank = self.make_exact_family()
        kwargs = dict(
            model_id="test/model", model_revision="a" * 40,
            model_file_sha256="b" * 64, layer_index=15,
            projection="gate_proj", activation_data_sha256="c" * 64,
            train_prompt_indices=(0, 1), holdout_prompt_indices=(2, 3),
            train_prompt_count=2, holdout_prompt_count=2,
            rank=rank, repeats=1,
        )
        with self.assertRaisesRegex(ValueError, "disjoint"):
            run_case(weight, train, holdout, **{**kwargs, "holdout_prompt_indices": (1, 2)})
        with self.assertRaisesRegex(ValueError, "duplicates"):
            run_case(weight, train, holdout, **{**kwargs, "train_prompt_indices": (0, 0)})

    def test_rejects_rank_above_training_output_rank_bound(self):
        weight, train, holdout, rank = self.make_exact_family()
        with self.assertRaisesRegex(ValueError, "rank must be"):
            fit_activation_weighted_factors(weight, train, min(train.shape[0], weight.shape[0]) + 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)

import unittest
import numpy as np

from hf_activation_subspace import activation_basis, apply_subspace, run_case


class ActivationSubspaceTests(unittest.TestCase):
    def make_exact_family(self):
        rng = np.random.default_rng(46)
        input_width, output_width, rank = 12, 9, 4
        q, _ = np.linalg.qr(rng.standard_normal((input_width, rank)))
        left = rng.standard_normal((output_width, rank)).astype(np.float32)
        weight = left @ q.T.astype(np.float32)
        train_latent = rng.standard_normal((28, rank)).astype(np.float32)
        holdout_latent = rng.standard_normal((11, rank)).astype(np.float32)
        train = train_latent @ q.T.astype(np.float32)
        holdout = holdout_latent @ q.T.astype(np.float32)
        return weight, train, holdout, rank

    def test_learns_only_training_subspace_and_reconstructs_holdout_outputs(self):
        weight, train, holdout, rank = self.make_exact_family()
        q = activation_basis(train, rank)
        approximation = apply_subspace(holdout, q, weight @ q)
        dense = holdout @ weight.T
        relative_error = np.linalg.norm(approximation - dense) / np.linalg.norm(dense)
        self.assertLess(relative_error, 1e-5)

    def test_run_case_records_disjoint_holdout_accuracy_and_fp16_storage(self):
        weight, train, holdout, rank = self.make_exact_family()
        record = run_case(
            weight,
            train,
            holdout,
            model_id="test/model",
            model_revision="a" * 40,
            model_file_sha256="b" * 64,
            layer_index=15,
            projection="gate_proj",
            activation_data_sha256="c" * 64,
            train_prompt_indices=(0, 1, 2),
            holdout_prompt_indices=(3, 4),
            train_prompt_count=3,
            holdout_prompt_count=2,
            rank=rank,
            repeats=2,
            batch_size=4,
        )
        self.assertLess(record.holdout_output_relative_error, 1e-3)
        self.assertEqual(record.output_relative_error, record.holdout_output_relative_error)
        self.assertEqual(record.activation_rows, train.shape[0] + holdout.shape[0])
        self.assertEqual(record.factor_dtype, "float16")
        self.assertEqual(record.residual_density_requested, 0.0)
        self.assertGreater(record.storage_ratio, 1.0)
        self.assertTrue(set(record.train_prompt_indices).isdisjoint(record.holdout_prompt_indices))

    def test_rejects_overlapping_prompt_indices(self):
        weight, train, holdout, rank = self.make_exact_family()
        with self.assertRaisesRegex(ValueError, "disjoint"):
            run_case(
                weight, train, holdout,
                model_id="test/model", model_revision="a" * 40,
                model_file_sha256="b" * 64, layer_index=15,
                projection="gate_proj", activation_data_sha256="c" * 64,
                train_prompt_indices=(0, 1), holdout_prompt_indices=(1, 2),
                train_prompt_count=2, holdout_prompt_count=2,
                rank=rank, repeats=1,
            )

    def test_rejects_rank_larger_than_training_sample_count(self):
        weight, train, holdout, rank = self.make_exact_family()
        with self.assertRaisesRegex(ValueError, "rank must be"):
            activation_basis(train, min(train.shape) + 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)

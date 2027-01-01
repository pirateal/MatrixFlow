import unittest

import numpy as np

from tensor_train import decompose, reconstruct


class TensorTrainTests(unittest.TestCase):
    def test_exact_round_trip(self):
        rng = np.random.default_rng(20270101)
        dense = rng.normal(size=(2, 3, 2, 2, 2))
        train = decompose(dense)
        rebuilt = reconstruct(train)
        np.testing.assert_allclose(rebuilt, dense, rtol=1e-12, atol=1e-12)
        self.assertEqual(train.discarded_frobenius_bound, 0.0)

    def test_rank_one_tensor_compresses_exactly(self):
        factors = [
            np.array([1.0, 2.0]),
            np.array([1.0, -1.0, 3.0]),
            np.array([2.0, 0.5]),
            np.array([1.5, -2.0]),
        ]
        dense = np.einsum("i,j,k,l->ijkl", *factors)
        train = decompose(dense, max_bond_dim=1)
        rebuilt = reconstruct(train)
        np.testing.assert_allclose(rebuilt, dense, rtol=1e-12, atol=1e-12)
        self.assertEqual(train.max_bond_dimension, 1)
        self.assertLessEqual(
            np.linalg.norm(dense - rebuilt),
            train.discarded_frobenius_bound + 1e-10,
        )
        self.assertLess(train.storage_elements, train.dense_elements)

    def test_truncation_reports_conservative_error_bound(self):
        rng = np.random.default_rng(42)
        dense = rng.normal(size=(2, 2, 2, 2, 2))
        train = decompose(dense, max_bond_dim=1)
        rebuilt = reconstruct(train)
        actual_error = np.linalg.norm(dense - rebuilt)
        self.assertGreater(train.discarded_frobenius_bound, 0.0)
        self.assertLessEqual(
            actual_error,
            train.discarded_frobenius_bound + 1e-10,
        )

    def test_relative_cutoff_validation(self):
        with self.assertRaises(ValueError):
            decompose(np.ones((2, 2)), relative_cutoff=1.0)
        with self.assertRaises(ValueError):
            decompose(np.ones((2, 2)), max_bond_dim=0)

    def test_rank_one_vector(self):
        dense = np.array([1.0, 2.0, 3.0])
        train = decompose(dense)
        np.testing.assert_array_equal(reconstruct(train), dense)


if __name__ == "__main__":
    unittest.main()

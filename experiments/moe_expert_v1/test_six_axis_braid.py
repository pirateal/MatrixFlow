import unittest
import numpy as np
from six_axis_braid import SixAxisCPWeights, SixAxisBraidCell, make_cp_tensor

class SixAxisTests(unittest.TestCase):
    def test_exact_cp_fit_and_direct_projection(self):
        w, _ = make_cp_tensor(shape=(5, 4, 4, 3, 3, 2), rank=2, seed=4)
        model = SixAxisCPWeights.fit(w, rank=2, iterations=80, seed=4)
        self.assertLess(model.fit_error, 2e-3)
        x = np.random.default_rng(5).normal(size=(2, 4, 3, 2)).astype(np.float32)
        expected = np.einsum('oiajbk,xijk->xoab', w, x, optimize=True)
        np.testing.assert_allclose(model.project(x), expected, rtol=2e-3, atol=2e-3)

    def test_storage_reduction_on_cp_structure(self):
        w, _ = make_cp_tensor(shape=(8, 8, 6, 6, 4, 4), rank=3, seed=9)
        model = SixAxisCPWeights.fit(w, rank=3, iterations=80, seed=9)
        self.assertLess(model.storage_bytes, model.dense_bytes)
        self.assertLess(model.fit_error, 3e-3)

    def test_random_control_does_not_fake_compression(self):
        rng = np.random.default_rng(10)
        w = rng.normal(size=(5, 5, 4, 4, 3, 3)).astype(np.float32)
        model = SixAxisCPWeights.fit(w, rank=2, iterations=35, seed=2)
        self.assertGreater(model.fit_error, 0.45)

    def test_feedback_finite_and_reset(self):
        w, _ = make_cp_tensor(shape=(6, 5, 4, 3, 3, 3), rank=3)
        model = SixAxisCPWeights.fit(w, rank=3, iterations=60, seed=7)
        cell = SixAxisBraidCell(model)
        x = np.ones((2, 5, 3, 2), np.float32)
        y = None
        for _ in range(25):
            y = cell.step(x)
        self.assertTrue(np.isfinite(y).all())
        self.assertLessEqual(float(np.max(np.abs(y))), 1.0)
        reset = cell.step(x, reset=True)
        fresh = SixAxisBraidCell(model).step(x)
        np.testing.assert_allclose(reset, fresh, atol=1e-7)

    def test_bad_rank_and_shape(self):
        with self.assertRaises(ValueError):
            SixAxisCPWeights.fit(np.zeros((2, 3, 4), np.float32), 2)
        with self.assertRaises(ValueError):
            SixAxisCPWeights.fit(np.zeros((2, 2, 2, 2, 2, 2), np.float32), 0)

if __name__ == '__main__':
    unittest.main()

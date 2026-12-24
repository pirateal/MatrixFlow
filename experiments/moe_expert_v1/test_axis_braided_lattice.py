import unittest
import numpy as np
from axis_braided_lattice import AxisBraidedWeights, AxisBraidedCell, make_structured_weight


class AxisBraidedTests(unittest.TestCase):
    def test_full_rank_reconstruction_and_projection(self):
        rng = np.random.default_rng(11)
        w = rng.normal(size=(5, 4, 3, 2)).astype(np.float32)
        model = AxisBraidedWeights.fit(w, w.shape)
        self.assertLess(np.linalg.norm(model.reconstruct() - w) / np.linalg.norm(w), 2e-6)
        x = rng.normal(size=(3, 4, 2)).astype(np.float32)
        expected = np.einsum("oipq,biq->bop", w, x)
        np.testing.assert_allclose(model.project(x), expected, rtol=2e-5, atol=2e-5)

    def test_low_rank_storage_and_error(self):
        w = make_structured_weight()
        model = AxisBraidedWeights.fit(w, (3, 3, 3, 3))
        err = np.linalg.norm(model.reconstruct() - w) / np.linalg.norm(w)
        self.assertLess(err, 0.15)
        self.assertLess(model.storage_bytes, model.dense_bytes)

    def test_feedback_is_bounded_and_repeatable(self):
        w = make_structured_weight()
        model = AxisBraidedWeights.fit(w, (3, 3, 3, 3))
        x = np.ones((2, w.shape[1], w.shape[3]), dtype=np.float32)
        cell = AxisBraidedCell(model)
        outputs = [cell.step(x) for _ in range(30)]
        self.assertTrue(np.isfinite(outputs[-1]).all())
        self.assertLess(float(np.max(np.abs(outputs[-1]))), 1.01)
        cell2 = AxisBraidedCell(model)
        np.testing.assert_allclose(cell2.step(x), AxisBraidedCell(model).step(x), atol=1e-7)

    def test_invalid_shapes(self):
        with self.assertRaises(ValueError):
            AxisBraidedWeights.fit(np.zeros((3, 4, 5), np.float32), (2, 2, 2, 2))


if __name__ == "__main__":
    unittest.main()

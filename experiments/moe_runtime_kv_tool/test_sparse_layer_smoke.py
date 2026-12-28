import unittest

import numpy as np

from checkpoint_metadata import CheckpointMetadataError
from checkpoint_sparse_layer_smoke import select_topk


class SparseRouterTests(unittest.TestCase):
    def test_topk_is_stable_and_normalized(self):
        selected, weights = select_topk(
            np.array([1.0, 4.0, 4.0, -1.0], dtype=np.float32),
            2,
            norm_topk_prob=True,
        )
        np.testing.assert_array_equal(selected, np.array([1, 2]))
        self.assertAlmostEqual(float(weights.sum()), 1.0, places=6)

    def test_router_scaling_is_applied_after_topk_normalization(self):
        selected, weights = select_topk(
            np.array([0.0, 1.0, 2.0, 3.0], dtype=np.float32),
            2,
            norm_topk_prob=True,
            routed_scaling_factor=2.5,
        )
        self.assertEqual(selected.tolist(), [3, 2])
        self.assertAlmostEqual(float(weights.sum()), 2.5, places=6)

    def test_no_topk_renormalization_preserves_softmax_mass(self):
        logits = np.array([0.0, 1.0, 2.0, 3.0], dtype=np.float32)
        selected, weights = select_topk(logits, 2, norm_topk_prob=False)
        softmax = np.exp(logits - logits.max())
        softmax /= softmax.sum()
        self.assertEqual(selected.tolist(), [3, 2])
        self.assertAlmostEqual(float(weights.sum()), float(softmax[selected].sum()), places=6)

    def test_rejects_nan_logits(self):
        with self.assertRaises(CheckpointMetadataError):
            select_topk(np.array([0.0, np.nan]), 1)

    def test_rejects_bad_topk(self):
        with self.assertRaises(CheckpointMetadataError):
            select_topk(np.array([0.0, 1.0]), 3)

if __name__ == "__main__":
    unittest.main()

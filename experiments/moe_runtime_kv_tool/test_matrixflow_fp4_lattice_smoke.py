import unittest

import torch

from checkpoint_metadata import CheckpointMetadataError
from checkpoint_matrixflow_fp4_lattice_smoke import output_metrics


class OutputMetricTests(unittest.TestCase):
    def test_identical_outputs_have_zero_error(self):
        value = torch.tensor([1.0, -2.0, 3.5], dtype=torch.float32)
        metrics = output_metrics(value, value.clone())
        self.assertEqual(metrics["max_abs_error"], 0.0)
        self.assertEqual(metrics["rmse"], 0.0)
        self.assertEqual(metrics["relative_l2_error"], 0.0)
        self.assertAlmostEqual(metrics["cosine_similarity"], 1.0, places=6)

    def test_relative_error_is_measured_against_reference(self):
        reference = torch.tensor([2.0, 0.0], dtype=torch.float32)
        candidate = torch.tensor([1.0, 0.0], dtype=torch.float32)
        metrics = output_metrics(reference, candidate)
        self.assertAlmostEqual(metrics["relative_l2_error"], 0.5, places=6)
        self.assertAlmostEqual(metrics["cosine_similarity"], 1.0, places=6)

    def test_shape_mismatch_is_rejected(self):
        with self.assertRaises(CheckpointMetadataError):
            output_metrics(torch.ones(4), torch.ones(3))


if __name__ == "__main__":
    unittest.main()

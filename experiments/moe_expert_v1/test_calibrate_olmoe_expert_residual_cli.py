import tempfile
import unittest
from pathlib import Path

import torch

from calibrate_olmoe_expert_residual import load_calibration_bundle, serializable_plan
from test_calibrated_sparse_residual import CalibratedSparseResidualTests


class CalibrateOLMoEResidualCliTests(unittest.TestCase):
    def test_loads_per_expert_calibration_and_sample_weights(self):
        generator = torch.Generator(device="cpu").manual_seed(314)
        activations = torch.randn(3, 11, 8, generator=generator)
        sample_weights = torch.linspace(0.1, 1.0, 11)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "calibration.pt"
            torch.save({"activations": activations, "sample_weights": sample_weights}, path)
            loaded, weights = load_calibration_bundle(path, experts=3, input_width=8)
        torch.testing.assert_close(loaded, activations)
        self.assertEqual(tuple(weights.shape), (11,))

    def test_loads_shared_calibration_matrix(self):
        activations = torch.randn(17, 8)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "calibration.pt"
            torch.save(activations, path)
            loaded, weights = load_calibration_bundle(path, experts=4, input_width=8)
        torch.testing.assert_close(loaded, activations)
        self.assertIsNone(weights)

    def test_rejects_bad_activation_shape_and_nonfinite_values(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "calibration.pt"
            torch.save(torch.zeros(3, 10, 7), path)
            with self.assertRaises(ValueError):
                load_calibration_bundle(path, experts=3, input_width=8)
            torch.save(torch.full((10, 8), float("nan")), path)
            with self.assertRaises(ValueError):
                load_calibration_bundle(path, experts=3, input_width=8)

    def test_exports_plain_tensor_plan_payload(self):
        fixture = CalibratedSparseResidualTests()
        weights, lattice, activations = fixture._fixture()
        from matrixflow_moe_sparse_residual import build_calibrated_sparse_residual_plan
        plan = build_calibrated_sparse_residual_plan(
            weights, lattice, activations,
            selection_metric="quantization",
            max_relative_error=0.99,
            max_calibration_output_error=0.99,
            min_calibration_improvement_vs_int4=0.0,
            max_storage_fraction_of_fp16=1.0,
            keep_fractions=(0.25, 0.5, 1.0),
        )
        payload = serializable_plan(plan)
        self.assertEqual(payload["format"], "matrixflow_calibrated_sparse_residual_v1")
        self.assertIn("base_lattice", payload)
        self.assertIsNotNone(payload["residual"])
        self.assertTrue(torch.is_tensor(payload["residual"]["packed"]))


if __name__ == "__main__":
    unittest.main()

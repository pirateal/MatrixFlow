"""Tests for activation-conditioned low-rank residual fitting."""
import unittest
import torch
from analyze_activation_residual import fit_activation_residual, apply_activation_residual


class ActivationResidualTests(unittest.TestCase):
    def test_recovers_low_rank_residual_map(self):
        torch.manual_seed(101)
        x = torch.randn(160, 12)
        mapping = torch.randn(12, 2)
        output_basis = torch.randn(2, 9)
        target = x @ mapping @ output_basis
        fitted_map, fitted_basis = fit_activation_residual(x, target, rank=2, ridge=1e-7)
        predicted = apply_activation_residual(x, fitted_map, fitted_basis)
        error = torch.linalg.vector_norm(target - predicted) / torch.linalg.vector_norm(target)
        self.assertLess(float(error), 0.005)

    def test_router_weighted_fit_remains_finite(self):
        torch.manual_seed(102)
        x = torch.randn(40, 8)
        target = x @ torch.randn(8, 3) @ torch.randn(3, 6)
        weights = torch.linspace(0.01, 1.0, 40)
        fitted_map, fitted_basis = fit_activation_residual(x, target, rank=3, sample_weights=weights)
        predicted = apply_activation_residual(x, fitted_map, fitted_basis)
        self.assertTrue(torch.isfinite(predicted).all())

    def test_empty_calibration_returns_no_correction(self):
        mapping, basis = fit_activation_residual(torch.empty(0, 4), torch.empty(0, 6), rank=2)
        self.assertIsNone(mapping)
        self.assertIsNone(basis)

    def test_invalid_sample_weights_rejected(self):
        with self.assertRaises(ValueError):
            fit_activation_residual(torch.randn(4, 3), torch.randn(4, 5), 2,
                                    sample_weights=torch.zeros(4))


if __name__ == "__main__":
    unittest.main()

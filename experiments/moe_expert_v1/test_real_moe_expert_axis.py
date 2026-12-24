"""Unit tests for the expert-axis low-rank factorization."""
import unittest

import torch

from analyze_real_moe_expert_axis import factor_expert_axis, relative_error


class ExpertAxisFactorizationTests(unittest.TestCase):
    def test_recovers_known_low_rank_expert_variation(self):
        torch.manual_seed(31)
        experts, features, rank = 8, 96, 2
        mean = torch.randn(features)
        coefficients = torch.randn(experts, rank)
        basis = torch.randn(rank, features)
        bank = (mean.unsqueeze(0) + coefficients @ basis).reshape(experts, 3, 4, 8)
        reconstructed, mean16, coeff16, basis16 = factor_expert_axis(bank, rank)
        self.assertLess(relative_error(bank, reconstructed), 0.001)
        self.assertEqual(tuple(mean16.shape), (features,))
        self.assertEqual(tuple(coeff16.shape), (experts, rank))
        self.assertEqual(tuple(basis16.shape), (rank, features))

    def test_rank_one_is_worse_than_full_rank_on_rank_two_bank(self):
        torch.manual_seed(32)
        experts, features, rank = 8, 80, 2
        mean = torch.randn(features)
        bank = (mean.unsqueeze(0) + torch.randn(experts, rank) @
                torch.randn(rank, features)).reshape(experts, 2, 4, 10)
        rank1, *_ = factor_expert_axis(bank, 1)
        rank2, *_ = factor_expert_axis(bank, 2)
        self.assertGreater(relative_error(bank, rank1), relative_error(bank, rank2))
        self.assertLess(relative_error(bank, rank2), 0.001)

    def test_centered_rank_cannot_exceed_experts_minus_one(self):
        torch.manual_seed(33)
        bank = torch.randn(4, 2, 3)
        with self.assertRaises(ValueError):
            factor_expert_axis(bank, 4)
        reconstructed, *_ = factor_expert_axis(bank, 3)
        self.assertEqual(tuple(reconstructed.shape), tuple(bank.shape))


if __name__ == "__main__":
    unittest.main()

"""Unit tests for the expert-axis low-rank factorization."""
import unittest

import torch

from analyze_real_moe_expert_axis import factor_expert_axis, relative_error, expert_axis_routed_forward, dense_routed_forward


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


    def test_direct_routed_factor_path_matches_reconstructed_bank(self):
        torch.manual_seed(34)
        experts, out_features, in_features = 6, 12, 10
        bank = torch.randn(experts, out_features, in_features)
        reconstructed, mean16, coeff16, basis16 = factor_expert_axis(bank, 3)
        x = torch.randn(5, in_features)
        indices = torch.tensor([[0, 1], [1, 3], [2, 5], [0, 4], [3, 5]])
        route = torch.rand(5, 2)
        route = route / route.sum(dim=1, keepdim=True)
        dense = (torch.einsum("bi,bkoi->bko", x, reconstructed[indices]) *
                 route.unsqueeze(-1)).sum(dim=1)
        factorized = expert_axis_routed_forward(
            x, indices, route, mean16, coeff16, basis16, out_features, in_features
        )
        self.assertLess(relative_error(dense, factorized), 1e-6)

    def test_grouped_dense_dispatch_matches_reference_einsum(self):
        torch.manual_seed(35)
        bank = torch.randn(5, 7, 9)
        x = torch.randn(11, 9)
        indices = torch.tensor([[0, 1], [1, 3], [2, 4], [0, 4], [3, 4], [2, 1], [0, 3], [4, 1], [2, 3], [0, 1], [4, 2]])
        route = torch.rand(11, 2)
        route = route / route.sum(dim=1, keepdim=True)
        reference = (torch.einsum("bi,bkoi->bko", x, bank[indices]) * route.unsqueeze(-1)).sum(dim=1)
        grouped = dense_routed_forward(x, indices, route, bank)
        self.assertLess(relative_error(reference, grouped), 1e-6)
    def test_centered_rank_cannot_exceed_experts_minus_one(self):
        torch.manual_seed(33)
        bank = torch.randn(4, 2, 3)
        with self.assertRaises(ValueError):
            factor_expert_axis(bank, 4)
        reconstructed, *_ = factor_expert_axis(bank, 3)
        self.assertEqual(tuple(reconstructed.shape), tuple(bank.shape))


if __name__ == "__main__":
    unittest.main()

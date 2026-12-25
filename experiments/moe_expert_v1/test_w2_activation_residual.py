"""Tests for expert-specific w2 routed projection analysis."""
import unittest

import torch

from analyze_w2_activation_residual import (
    aggregate_routed_assignments,
    dense_w2_assignment_outputs,
    factorized_w2_assignment_outputs,
)


class W2ActivationResidualTests(unittest.TestCase):
    def test_aggregates_topk_expert_outputs_by_token_id(self):
        assignment_outputs = torch.tensor([
            [1.0, 2.0],
            [3.0, 4.0],
            [5.0, 6.0],
        ])
        token_ids = torch.tensor([7, 7, 9])
        weights = torch.tensor([0.25, 0.75, 1.0])
        output, sorted_tokens = aggregate_routed_assignments(
            assignment_outputs, token_ids, weights
        )
        self.assertEqual(sorted_tokens.tolist(), [7, 9])
        self.assertTrue(torch.allclose(
            output,
            torch.tensor([[2.5, 3.5], [5.0, 6.0]])
        ))

    def test_grouped_dense_projection_uses_each_experts_w2_matrix(self):
        inputs = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
        expert_ids = torch.tensor([0, 1, 0])
        bank = torch.tensor([
            [[1.0, 0.0], [0.0, 1.0]],
            [[2.0, 0.0], [0.0, 2.0]],
        ])
        result = dense_w2_assignment_outputs(inputs, expert_ids, bank)
        self.assertTrue(torch.equal(
            result,
            torch.tensor([[1.0, 2.0], [6.0, 8.0], [5.0, 6.0]])
        ))

    def test_direct_factorized_path_matches_reconstructed_expert_bank(self):
        torch.manual_seed(42)
        experts, out_features, in_features, rank = 4, 5, 6, 2
        mean = torch.randn(out_features, in_features)
        coeff = torch.randn(experts, rank)
        basis = torch.randn(rank, out_features, in_features)
        bank = mean.unsqueeze(0) + torch.einsum("er,roi->eoi", coeff, basis)
        mean16 = mean.to(torch.float16)
        coeff16 = coeff.to(torch.float16)
        basis16 = basis.reshape(rank, -1).to(torch.float16)

        inputs = torch.randn(20, in_features)
        expert_ids = torch.tensor([i % experts for i in range(20)])
        direct = factorized_w2_assignment_outputs(
            inputs, expert_ids, mean16, coeff16, basis16,
            out_features, in_features
        )
        reconstructed = mean16.float().unsqueeze(0) + (
            coeff16.float() @ basis16.float()
        ).reshape(experts, out_features, in_features)
        expected = dense_w2_assignment_outputs(inputs, expert_ids, reconstructed)
        self.assertTrue(torch.allclose(direct, expected, rtol=2e-3, atol=2e-3))

    def test_invalid_assignment_shapes_rejected(self):
        with self.assertRaises(ValueError):
            aggregate_routed_assignments(torch.zeros(2, 3), torch.tensor([1]), torch.tensor([1.0]))
        with self.assertRaises(ValueError):
            aggregate_routed_assignments(torch.zeros(2, 3), torch.tensor([-1, 0]), torch.tensor([1.0, 1.0]))


if __name__ == "__main__":
    unittest.main()

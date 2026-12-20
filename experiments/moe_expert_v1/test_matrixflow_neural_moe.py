"""CPU tests for trainable 5D cross-expert MatrixFlow neural banks."""
import unittest
import torch

from matrixflow_neural_moe import (
    MatrixFlowCrossLatticeMoEBank,
    MatrixFlowCrossLatticeMoEBlock,
)


class TestMatrixFlowCrossLatticeMoEBank(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(921)

    def test_topk_expert_outputs_match_independent_expert_calls(self):
        bank = MatrixFlowCrossLatticeMoEBank(
            8, 64, 32, tile_in=16, tile_out=8,
            rank_in=4, rank_out=3, nonlinear_cells=True,
        )
        x = torch.randn(4, 64)
        selected = torch.tensor([1, 3, 5])
        output = bank(x, selected)
        expected = torch.stack([
            torch.stack([bank(x[b], [expert])[0] for expert in selected.tolist()])
            for b in range(x.shape[0])
        ])
        torch.testing.assert_close(output, expected, rtol=1e-5, atol=1e-5)

    def test_per_token_routing_and_weighted_aggregation(self):
        bank = MatrixFlowCrossLatticeMoEBank(
            8, 64, 32, tile_in=16, tile_out=8,
            rank_in=4, rank_out=3, nonlinear_cells=True,
        )
        x = torch.randn(4, 64)
        indices = torch.tensor([[1, 2], [0, 3], [4, 7], [6, 5]])
        routed = bank(x, indices)
        self.assertEqual(tuple(routed.shape), (4, 2, 32))
        weights = torch.rand(4, 2)
        combined = bank(x, indices, weights)
        expected = (routed * weights.unsqueeze(-1)).sum(dim=1)
        torch.testing.assert_close(combined, expected, rtol=1e-6, atol=1e-6)

    def test_selected_expert_cores_backpropagate(self):
        bank = MatrixFlowCrossLatticeMoEBank(
            8, 64, 32, tile_in=16, tile_out=8,
            rank_in=4, rank_out=3, nonlinear_cells=True,
        )
        x = torch.randn(4, 64, requires_grad=True)
        result = bank(x, torch.tensor([[1, 2], [0, 3], [4, 7], [6, 5]])).square().mean()
        result.backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        for parameter in bank.parameters():
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all())

    def test_64_expert_bank_has_more_than_100x_fewer_linear_parameters(self):
        bank = MatrixFlowCrossLatticeMoEBank(
            64, 2048, 1024, tile_in=128, tile_out=64,
            rank_in=8, rank_out=8, nonlinear_cells=False,
        )
        self.assertLess(bank.parameter_count, bank.dense_parameter_count)
        self.assertGreater(bank.dense_parameter_count / bank.parameter_count, 100.0)
        self.assertEqual(bank.parameter_count, 1_204_224)


    def test_sequence_shaped_tokens_with_per_token_routing(self):
        torch.manual_seed(923)
        block = MatrixFlowCrossLatticeMoEBlock(
            num_experts=4, hidden_size=64, intermediate_size=32,
            tile_in=16, tile_out=8, rank=3, nonlinear_cells=True,
        )
        inputs = torch.randn(2, 3, 64, requires_grad=True)
        indices = torch.tensor([
            [[0, 1], [2, 3], [1, 3]],
            [[3, 2], [0, 2], [1, 0]],
        ])
        weights = torch.tensor([
            [[0.4, 0.6], [0.25, 0.75], [0.5, 0.5]],
            [[0.7, 0.3], [0.2, 0.8], [0.6, 0.4]],
        ])
        outputs = block(inputs, indices, weights)
        self.assertEqual(tuple(outputs.shape), (2, 3, 64))
        outputs.square().mean().backward()
        self.assertTrue(torch.isfinite(inputs.grad).all())
        for parameter in block.parameters():
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all())

    def test_rejects_bad_expert_indices(self):
        bank = MatrixFlowCrossLatticeMoEBank(4, 32, 16, 8, 4, 2, 2)
        with self.assertRaises(IndexError):
            bank(torch.randn(2, 32), [0, 5])


class TestMatrixFlowCrossLatticeMoEBlock(unittest.TestCase):
    def test_gate_up_down_block_with_per_token_topk_routing(self):
        torch.manual_seed(922)
        block = MatrixFlowCrossLatticeMoEBlock(
            num_experts=4, hidden_size=64, intermediate_size=32,
            tile_in=16, tile_out=8, rank=3, nonlinear_cells=True,
        )
        inputs = torch.randn(3, 64, requires_grad=True)
        indices = torch.tensor([[0, 1], [2, 3], [1, 3]])
        weights = torch.tensor([[0.4, 0.6], [0.25, 0.75], [0.5, 0.5]])
        result = block(inputs, indices, weights)
        self.assertEqual(tuple(result.shape), (3, 64))
        result.square().mean().backward()
        self.assertIsNotNone(inputs.grad)
        self.assertTrue(torch.isfinite(inputs.grad).all())
        for parameter in block.parameters():
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all())


if __name__ == "__main__":
    unittest.main(verbosity=2)

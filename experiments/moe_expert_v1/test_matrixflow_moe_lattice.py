"""CPU tests for the 5D cross-expert shared-basis lattice."""
import unittest
import torch

from matrixflow_int4 import packed_int4_linear_groupwise
from matrixflow_moe_lattice import (
    _expert_residual_view,
    decompose_expert_bank,
    multi_expert_lattice_forward,
    multi_expert_storage_report,
)


def make_shared_expert_bank(noise: float, seed: int = 77):
    experts, out_features, in_features = 8, 128, 256
    tile_out, tile_in, rank = 32, 64, 4
    n_rows, n_cols = out_features // tile_out, in_features // tile_in
    generator = torch.Generator().manual_seed(seed)
    row_bases = [
        torch.linalg.qr(torch.randn(tile_out, rank, generator=generator)).Q
        for _ in range(n_rows)
    ]
    col_bases = [
        torch.linalg.qr(torch.randn(tile_in, rank, generator=generator)).Q.T
        for _ in range(n_cols)
    ]
    weights = torch.empty(experts, out_features, in_features)
    for expert in range(experts):
        for row in range(n_rows):
            for col in range(n_cols):
                core = torch.randn(rank, rank, generator=generator) * 0.1
                weights[
                    expert,
                    row*tile_out:(row+1)*tile_out,
                    col*tile_in:(col+1)*tile_in,
                ] = row_bases[row] @ core @ col_bases[col]
    if noise:
        weights += noise * torch.randn(weights.shape, generator=generator)
    return weights


class TestMatrixFlowCrossExpertLattice(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(4)

    def test_shared_expert_bases_select_base_only(self):
        weights = make_shared_expert_bank(0.0)
        lattice = decompose_expert_bank(
            weights, 32, 64, 4, 4, alternating_passes=2,
            residual_group_size=64, base_only_tolerance=0.01,
        )
        self.assertEqual(lattice.mode, "shared_expert_lattice_base_only")
        self.assertLess(lattice.selected_relative_error, 0.002)
        self.assertLess(lattice.storage_nbytes, weights.numel() * 2 / 20)

    def test_selected_expert_outputs_match_dense_teacher(self):
        weights = make_shared_expert_bank(0.0)
        lattice = decompose_expert_bank(weights, 32, 64, 4, 4, 2, 64)
        inputs = torch.randn(256)
        selected = [1, 3, 6]
        expected = torch.stack([weights[expert] @ inputs for expert in selected])
        actual = multi_expert_lattice_forward(inputs, selected, lattice)
        torch.testing.assert_close(actual, expected, rtol=2e-3, atol=2e-3)

    def test_topk_router_weights_aggregate_expert_outputs(self):
        weights = make_shared_expert_bank(0.0)
        lattice = decompose_expert_bank(weights, 32, 64, 4, 4, 2, 64)
        inputs = torch.randn(3, 256)
        selected = [0, 2, 7]
        router = torch.tensor([0.2, 0.3, 0.5])
        unweighted = multi_expert_lattice_forward(inputs, selected, lattice)
        expected = (unweighted * router.view(1, 3, 1)).sum(dim=1)
        actual = multi_expert_lattice_forward(inputs, selected, lattice, router)
        torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)

    def test_noisy_shared_expert_structure_beats_plain_int4_error(self):
        weights = make_shared_expert_bank(0.005)
        lattice = decompose_expert_bank(weights, 32, 64, 4, 4, 2, 64)
        self.assertEqual(lattice.mode, "shared_expert_lattice_plus_int4_residual")
        self.assertLess(
            lattice.selected_relative_error,
            lattice.int4_baseline_relative_error * 0.9,
        )
        report = multi_expert_storage_report(lattice)
        self.assertLess(report["total_storage_bytes"], report["dense_fp16_bytes"] * 0.75)

    def test_unrelated_experts_fall_back_to_plain_int4(self):
        generator = torch.Generator().manual_seed(810)
        weights = torch.randn(8, 128, 256, generator=generator) * 0.04
        lattice = decompose_expert_bank(weights, 32, 64, 4, 4, 1, 64)
        self.assertEqual(lattice.mode, "int4_fallback")
        inputs = torch.randn(256, generator=generator)
        selected = [2, 5]
        actual = multi_expert_lattice_forward(inputs, selected, lattice)
        expected = torch.stack([
            packed_int4_linear_groupwise(
                inputs, _expert_residual_view(lattice.residual, expert, 128)
            ) for expert in selected
        ])
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


    def test_per_token_router_matches_dense_selected_experts(self):
        weights = make_shared_expert_bank(0.0)
        lattice = decompose_expert_bank(weights, 32, 64, 4, 4, 2, 64)
        inputs = torch.randn(3, 256)
        indices = torch.tensor([[0, 1], [3, 5], [2, 7]])
        expected = torch.stack([
            torch.stack([weights[int(expert)] @ inputs[b] for expert in indices[b]])
            for b in range(inputs.shape[0])
        ])
        actual = multi_expert_lattice_forward(inputs, indices, lattice)
        torch.testing.assert_close(actual, expected, rtol=2e-3, atol=2e-3)

    def test_per_token_router_weighted_aggregation(self):
        weights = make_shared_expert_bank(0.0)
        lattice = decompose_expert_bank(weights, 32, 64, 4, 4, 2, 64)
        inputs = torch.randn(3, 256)
        indices = torch.tensor([[0, 1], [3, 5], [2, 7]])
        routing = torch.tensor([[0.2, 0.8], [0.7, 0.3], [0.4, 0.6]])
        unweighted = multi_expert_lattice_forward(inputs, indices, lattice)
        expected = (unweighted * routing.unsqueeze(-1)).sum(dim=1)
        actual = multi_expert_lattice_forward(inputs, indices, lattice, routing)
        torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)

    def test_per_token_router_hybrid_residual_matches_dense_teacher(self):
        weights = make_shared_expert_bank(0.0005)
        lattice = decompose_expert_bank(weights, 32, 64, 4, 4, 2, 64)
        self.assertEqual(lattice.mode, "shared_expert_lattice_plus_int4_residual")
        inputs = torch.randn(2, 256)
        indices = torch.tensor([[0, 2], [4, 7]])
        expected = torch.stack([
            torch.stack([weights[int(expert)] @ inputs[b] for expert in indices[b]])
            for b in range(inputs.shape[0])
        ])
        actual = multi_expert_lattice_forward(inputs, indices, lattice)
        relative_error = torch.linalg.vector_norm(actual - expected) / torch.linalg.vector_norm(expected)
        self.assertLess(relative_error.item(), 0.02)

    def test_per_token_router_plain_int4_fallback(self):
        generator = torch.Generator().manual_seed(811)
        weights = torch.randn(8, 128, 256, generator=generator) * 0.04
        lattice = decompose_expert_bank(weights, 32, 64, 4, 4, 1, 64)
        self.assertEqual(lattice.mode, "int4_fallback")
        inputs = torch.randn(2, 256, generator=generator)
        indices = torch.tensor([[0, 4], [2, 7]])
        actual = multi_expert_lattice_forward(inputs, indices, lattice)
        expected = torch.empty_like(actual)
        for b in range(inputs.shape[0]):
            for k in range(indices.shape[1]):
                expert = int(indices[b, k])
                expected[b, k] = packed_int4_linear_groupwise(
                    inputs[b], _expert_residual_view(lattice.residual, expert, 128)
                )
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


    def test_sequence_axis_and_per_token_routing(self):
        weights = make_shared_expert_bank(0.0)
        lattice = decompose_expert_bank(weights, 32, 64, 4, 4, 2, 64)
        inputs = torch.randn(2, 3, 256)
        indices = torch.tensor([
            [[0, 1], [2, 3], [1, 3]],
            [[3, 2], [0, 2], [1, 0]],
        ])
        expected = torch.stack([
            torch.stack([
                torch.stack([weights[int(expert)] @ inputs[b, t] for expert in indices[b, t]])
                for t in range(inputs.shape[1])
            ])
            for b in range(inputs.shape[0])
        ])
        actual = multi_expert_lattice_forward(inputs, indices, lattice)
        self.assertEqual(tuple(actual.shape), (2, 3, 2, 128))
        torch.testing.assert_close(actual, expected, rtol=2e-3, atol=2e-3)

        routing = torch.full((2, 3, 2), 0.5)
        expected_routed = (expected * routing.unsqueeze(-1)).sum(dim=2)
        actual_routed = multi_expert_lattice_forward(inputs, indices, lattice, routing)
        self.assertEqual(tuple(actual_routed.shape), (2, 3, 128))
        torch.testing.assert_close(actual_routed, expected_routed, rtol=2e-3, atol=2e-3)

    def test_invalid_expert_id_is_rejected(self):
        weights = make_shared_expert_bank(0.0)
        lattice = decompose_expert_bank(weights, 32, 64, 4, 4, 0, 64)
        with self.assertRaises(IndexError):
            multi_expert_lattice_forward(torch.randn(256), [99], lattice)


if __name__ == "__main__":
    unittest.main(verbosity=2)

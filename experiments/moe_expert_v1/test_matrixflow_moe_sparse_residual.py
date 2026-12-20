"""CPU tests for sparse block INT4 residuals on the 5D expert lattice."""
import unittest
import torch

from matrixflow_int4 import pack_signed_int4, packed_int4_linear_groupwise
from matrixflow_moe_lattice import decompose_expert_bank
from matrixflow_moe_sparse_residual import (
    build_sparse_residual_plan,
    multi_expert_sparse_residual_forward,
    sparse_residual_storage_report,
)


def make_shared_expert_bank(noise: float = 0.0005, seed: int = 77):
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


def dense_selected_outputs(weights, inputs, indices):
    return torch.stack([
        torch.stack([
            weights[int(expert)] @ inputs[batch_id]
            for expert in indices[batch_id]
        ])
        for batch_id in range(inputs.shape[0])
    ])


class TestSparseLatticeResidual(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(4)
        torch.manual_seed(20261220)
        self.weights = make_shared_expert_bank()
        self.lattice = decompose_expert_bank(
            self.weights, tile_out=32, tile_in=64,
            rank_out=4, rank_in=4, alternating_passes=2,
            residual_group_size=64,
        )

    def test_selects_half_sparse_residual_for_requested_error(self):
        plan = build_sparse_residual_plan(
            self.weights, self.lattice, max_relative_error=0.04
        )
        self.assertEqual(plan.mode, "shared_lattice_plus_sparse_block_int4")
        self.assertEqual(plan.residual.active_blocks, 64)
        self.assertEqual(plan.residual.total_blocks, 128)
        self.assertAlmostEqual(plan.residual.active_fraction, 0.5)
        self.assertLess(plan.selected_relative_error, 0.04)
        self.assertLess(
            plan.selected_relative_error,
            plan.int4_baseline_relative_error * 0.9,
        )

    def test_sparse_storage_smaller_than_dense_residual_hybrid(self):
        plan = build_sparse_residual_plan(
            self.weights, self.lattice, max_relative_error=0.04
        )
        report = sparse_residual_storage_report(plan, self.weights)
        dense_hybrid_bytes = (
            self.lattice.base_storage_bytes + self.lattice.residual.storage_nbytes
        )
        self.assertLess(report["total_storage_bytes"], dense_hybrid_bytes)
        self.assertGreater(report["storage_ratio_vs_fp16"], 6.0)
        self.assertEqual(
            report["total_storage_bytes"],
            report["base_storage_bytes"] + report["sparse_residual_storage_bytes"],
        )

    def test_per_token_topk_output_and_router_match_dense_shape(self):
        plan = build_sparse_residual_plan(
            self.weights, self.lattice, max_relative_error=0.04
        )
        inputs = torch.randn(6, 256)
        indices = torch.tensor([
            [0, 1], [3, 5], [2, 7], [1, 4], [6, 0], [7, 3]
        ])
        expected = dense_selected_outputs(self.weights, inputs, indices)
        actual = multi_expert_sparse_residual_forward(inputs, indices, plan)
        self.assertEqual(tuple(actual.shape), (6, 2, 128))
        relative_error = (
            torch.linalg.vector_norm(actual - expected)
            / torch.linalg.vector_norm(expected).clamp_min(1e-12)
        )
        self.assertLess(relative_error.item(), 0.05)

        router = torch.rand(6, 2)
        routed = multi_expert_sparse_residual_forward(inputs, indices, plan, router)
        expected_routed = (expected * router.unsqueeze(-1)).sum(dim=1)
        self.assertEqual(tuple(routed.shape), (6, 128))
        routed_error = torch.linalg.vector_norm(routed - expected_routed) / torch.linalg.vector_norm(expected_routed).clamp_min(1e-12)
        self.assertLess(routed_error.item(), 0.05)

    def test_sequence_axis_and_six_axis_routing(self):
        plan = build_sparse_residual_plan(
            self.weights, self.lattice, max_relative_error=0.04
        )
        inputs = torch.randn(2, 3, 256)
        indices = torch.tensor([
            [[0, 1], [2, 3], [4, 5]],
            [[7, 6], [5, 4], [3, 2]],
        ])
        flat_inputs = inputs.reshape(-1, 256)
        flat_indices = indices.reshape(-1, 2)
        expected = dense_selected_outputs(self.weights, flat_inputs, flat_indices)
        expected = expected.reshape(2, 3, 2, 128)
        actual = multi_expert_sparse_residual_forward(inputs, indices, plan)
        self.assertEqual(tuple(actual.shape), (2, 3, 2, 128))
        relative_error = (
            torch.linalg.vector_norm(actual - expected)
            / torch.linalg.vector_norm(expected).clamp_min(1e-12)
        )
        self.assertLess(relative_error.item(), 0.05)

        router = torch.full((2, 3, 2), 0.5)
        routed = multi_expert_sparse_residual_forward(inputs, indices, plan, router)
        expected_routed = (expected * router.unsqueeze(-1)).sum(dim=2)
        self.assertEqual(tuple(routed.shape), (2, 3, 128))
        routed_error = torch.linalg.vector_norm(routed - expected_routed) / torch.linalg.vector_norm(expected_routed).clamp_min(1e-12)
        self.assertLess(routed_error.item(), 0.05)

    def test_looser_quality_target_uses_base_only_without_residual(self):
        plan = build_sparse_residual_plan(
            self.weights, self.lattice, max_relative_error=0.06
        )
        self.assertEqual(plan.mode, "shared_lattice_base_only")
        self.assertIsNone(plan.residual)
        self.assertAlmostEqual(plan.storage_nbytes, self.lattice.base_storage_bytes)

    def test_global_topk_list_matches_manual_selected_experts(self):
        plan = build_sparse_residual_plan(
            self.weights, self.lattice, max_relative_error=0.04
        )
        inputs = torch.randn(4, 256)
        indices = torch.tensor([1, 4, 7])
        actual = multi_expert_sparse_residual_forward(inputs, indices, plan)
        expected = torch.stack([
            torch.stack([self.weights[e] @ x for e in indices])
            for x in inputs
        ])
        self.assertEqual(tuple(actual.shape), (4, 3, 128))
        error = torch.linalg.vector_norm(actual - expected) / torch.linalg.vector_norm(expected)
        self.assertLess(error.item(), 0.05)


    def test_unstructured_expert_bank_selects_int4_fallback(self):
        from matrixflow_moe_sparse_residual import SparseResidualPlan
        generator = torch.Generator().manual_seed(810)
        random_weights = torch.randn(8, 128, 256, generator=generator) * 0.04
        random_lattice = decompose_expert_bank(
            random_weights, tile_out=32, tile_in=64,
            rank_out=4, rank_in=4, alternating_passes=1,
            residual_group_size=64,
        )
        plan = build_sparse_residual_plan(
            random_weights, random_lattice, max_relative_error=0.04
        )
        self.assertEqual(plan.mode, "int4_fallback")
        self.assertIsNotNone(plan.fallback_weights)
        inputs = torch.randn(3, 256, generator=generator)
        indices = torch.tensor([[0, 2], [4, 6], [1, 7]])
        actual = multi_expert_sparse_residual_forward(inputs, indices, plan)
        expected = torch.empty_like(actual)
        for batch_id in range(inputs.shape[0]):
            for topk_id in range(indices.shape[1]):
                expert = int(indices[batch_id, topk_id])
                start = expert * random_weights.shape[1]
                from matrixflow_int4 import PackedInt4Weights
                q4 = PackedInt4Weights(
                    packed=plan.fallback_weights.packed[start:start+128],
                    scales=plan.fallback_weights.scales[start:start+128],
                    shape=(128, 256),
                    group_size=plan.fallback_weights.group_size,
                    original_dtype=plan.fallback_weights.original_dtype,
                )
                expected[batch_id, topk_id] = packed_int4_linear_groupwise(
                    inputs[batch_id], q4
                )
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_sparse_tile_packing_rejects_invalid_fraction(self):
        from matrixflow_moe_sparse_residual import pack_sparse_block_residual
        with self.assertRaises(ValueError):
            pack_sparse_block_residual(self.weights, 32, 64, 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)

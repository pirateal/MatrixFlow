"""CPU tests for trainable MatrixFlow cross-lattice neural layers."""
import unittest
import torch

from matrixflow_neural_lattice import (
    MatrixFlowCrossLatticeExpert,
    MatrixFlowCrossLatticeLayer,
)
from matrixflow_tensor_lattice import tensor_lattice_decompose, tensor_lattice_linear
from test_matrixflow_tensor_lattice import shared_basis_matrix
from train_tensor_lattice_demo import run_demo


class TestMatrixFlowNeuralLattice(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(20261220)

    def test_factorized_layer_matches_base_only_cpu_reference(self):
        weight = shared_basis_matrix(noise=0.0)
        lattice = tensor_lattice_decompose(
            weight, 32, 64, 4, 4, alternating_passes=2,
            residual_group_size=64, base_only_tolerance=0.01,
        )
        layer = MatrixFlowCrossLatticeLayer.from_decomposition(lattice)
        x = torch.randn(5, weight.shape[1])
        expected = tensor_lattice_linear(x, lattice)
        actual = layer(x)
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)

    def test_nonlinear_cell_layer_backpropagates(self):
        layer = MatrixFlowCrossLatticeLayer(
            in_features=64, out_features=32, tile_in=16, tile_out=8,
            rank_in=4, rank_out=3, nonlinear_cells=True,
        )
        x = torch.randn(7, 64, requires_grad=True)
        output = layer(x)
        loss = output.square().mean()
        loss.backward()
        self.assertEqual(tuple(output.shape), (7, 32))
        self.assertIsNotNone(x.grad)
        self.assertTrue(torch.isfinite(x.grad).all())
        for parameter in layer.parameters():
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all())

    def test_expert_composition_runs_with_gate_up_down(self):
        expert = MatrixFlowCrossLatticeExpert(
            hidden_size=64, intermediate_size=32, tile_in=16,
            tile_out=8, rank=3, nonlinear_cells=True,
        )
        x = torch.randn(2, 64)
        y = expert(x)
        self.assertEqual(tuple(y.shape), (2, 64))
        y.sum().backward()
        self.assertTrue(all(p.grad is not None for p in expert.parameters()))

    def test_parameter_count_is_below_dense_layer(self):
        layer = MatrixFlowCrossLatticeLayer(
            in_features=2048, out_features=1024, tile_in=128,
            tile_out=64, rank_in=8, rank_out=8,
            nonlinear_cells=False,
        )
        self.assertLess(layer.parameter_count, layer.dense_parameter_count)
        self.assertLess(layer.dense_parameter_count / layer.parameter_count, 100)

    def test_nonlinear_layer_learns_teacher_mapping(self):
        report = run_demo(steps=80, samples=128, threads=2)
        self.assertGreater(report["mse_reduction_factor"], 5.0)
        self.assertLess(report["final_mse"], report["initial_mse"])

    def test_rejects_bad_feature_geometry(self):
        with self.assertRaises(ValueError):
            MatrixFlowCrossLatticeLayer(63, 32, tile_in=16, tile_out=8)


if __name__ == "__main__":
    unittest.main(verbosity=2)

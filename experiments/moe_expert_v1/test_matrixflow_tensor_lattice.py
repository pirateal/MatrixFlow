"""CPU correctness tests for the MatrixFlow 4D tensor-lattice projection."""
import unittest
import torch

from matrixflow_int4 import packed_int4_linear_groupwise
from matrixflow_tensor_lattice import (
    lattice_storage_report,
    tensor_lattice_decompose,
    tensor_lattice_linear,
    tensor_lattice_reconstruct,
)


def shared_basis_matrix(noise: float, seed: int = 321):
    out_features, in_features = 128, 256
    tile_rows, tile_cols = 32, 64
    rank_out = rank_in = 4
    n_rows = out_features // tile_rows
    n_cols = in_features // tile_cols
    generator = torch.Generator().manual_seed(seed)
    row_bases = [
        torch.linalg.qr(torch.randn(tile_rows, rank_out, generator=generator)).Q
        for _ in range(n_rows)
    ]
    col_bases = [
        torch.linalg.qr(torch.randn(tile_cols, rank_in, generator=generator)).Q.T
        for _ in range(n_cols)
    ]
    weight = torch.zeros(out_features, in_features)
    for i in range(n_rows):
        for j in range(n_cols):
            core = torch.randn(rank_out, rank_in, generator=generator) * 0.1
            weight[
                i * tile_rows:(i + 1) * tile_rows,
                j * tile_cols:(j + 1) * tile_cols,
            ] = row_bases[i] @ core @ col_bases[j]
    if noise:
        weight += noise * torch.randn(weight.shape, generator=generator)
    return weight


class TestMatrixFlowTensorLattice(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(4)

    def test_shared_structure_selects_base_only(self):
        weight = shared_basis_matrix(noise=0.0)
        lattice = tensor_lattice_decompose(
            weight, 32, 64, 4, 4, alternating_passes=2,
            residual_group_size=64, base_only_tolerance=0.01,
        )
        self.assertEqual(lattice.mode, "shared_lattice_base_only")
        self.assertLess(lattice.selected_relative_error, 0.002)
        self.assertLess(lattice.storage_nbytes, weight.numel() * 2 / 10)
        torch.testing.assert_close(
            tensor_lattice_reconstruct(lattice), weight, rtol=2e-3, atol=2e-3
        )

    def test_moderate_noise_uses_lattice_plus_residual(self):
        weight = shared_basis_matrix(noise=0.005)
        lattice = tensor_lattice_decompose(
            weight, 32, 64, 4, 4, alternating_passes=2,
            residual_group_size=64,
        )
        self.assertEqual(lattice.mode, "shared_lattice_plus_int4_residual")
        self.assertLess(
            lattice.selected_relative_error,
            lattice.int4_baseline_relative_error * 0.9,
        )
        self.assertLess(lattice.storage_nbytes, weight.numel() * 2 * 0.75)

    def test_unstructured_matrix_falls_back_to_packed_int4(self):
        generator = torch.Generator().manual_seed(111)
        weight = torch.randn(128, 256, generator=generator) * 0.04
        lattice = tensor_lattice_decompose(
            weight, 32, 64, 4, 4, alternating_passes=1,
            residual_group_size=64,
        )
        self.assertEqual(lattice.mode, "int4_fallback")
        self.assertAlmostEqual(
            lattice.selected_relative_error,
            lattice.int4_baseline_relative_error,
            places=6,
        )
        x = torch.randn(256, generator=generator)
        actual = tensor_lattice_linear(x, lattice)
        expected = packed_int4_linear_groupwise(x, lattice.residual)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_batched_projection_matches_reconstructed_matrix(self):
        weight = shared_basis_matrix(noise=0.005)
        lattice = tensor_lattice_decompose(
            weight, 32, 64, 4, 4, alternating_passes=2,
            residual_group_size=64,
        )
        x = torch.randn(3, weight.shape[1])
        output = tensor_lattice_linear(x, lattice)
        reconstructed = tensor_lattice_reconstruct(lattice)
        torch.testing.assert_close(
            output, x @ reconstructed.T, rtol=2e-5, atol=2e-5
        )

    def test_report_counts_lattice_and_residual_storage(self):
        weight = shared_basis_matrix(noise=0.005)
        lattice = tensor_lattice_decompose(
            weight, 32, 64, 4, 4, residual_group_size=64
        )
        report = lattice_storage_report(lattice, weight)
        self.assertEqual(
            report["total_storage_bytes"],
            report["base_storage_bytes"] + report["residual_storage_bytes"],
        )
        self.assertGreater(report["storage_ratio_vs_fp16"], 1.0)

    def test_rejects_incompatible_tile_geometry(self):
        with self.assertRaises(ValueError):
            tensor_lattice_decompose(torch.randn(127, 256), 32, 64, 4, 4)


if __name__ == "__main__":
    unittest.main(verbosity=2)

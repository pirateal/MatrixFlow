import unittest
import torch
from adaptive_lattice import adaptive_lattice_matmul
from weight_aware_lattice import WeightAwareLattice

class WeightAwareLatticeTests(unittest.TestCase):
    def test_static_weight_energy_changes_bad_activation_only_choice(self):
        # Equal activation energy: activation-only tie-breaks to cell 0,
        # although cell 1 carries 100x larger output energy.
        w = torch.zeros(4, 8)
        w[:, 0:2] = 0.01
        w[:, 2:4] = 5.0
        x = torch.ones(8)
        baseline = adaptive_lattice_matmul(w, x, tile_in=2, active_fraction=0.25)
        aware = WeightAwareLattice(w, tile_in=2)(x, active_fraction=0.25)
        self.assertEqual(baseline.selected_cells.tolist(), [[0]])
        self.assertEqual(aware.selected_cells.tolist(), [[1]])
        dense = w @ x
        base_error = torch.linalg.vector_norm(dense-baseline.output)
        aware_error = torch.linalg.vector_norm(dense-aware.output)
        self.assertLess(aware_error, base_error)

    def test_full_cell_budget_is_exact(self):
        torch.manual_seed(5)
        w, x = torch.randn(11, 24), torch.randn(3, 24)
        result = WeightAwareLattice(w, 4)(x, 1.0)
        torch.testing.assert_close(result.output, x @ w.T)
        self.assertEqual(result.mac_fraction, 1.0)

    def test_static_metadata_and_per_token_routes(self):
        w = torch.zeros(2, 8)
        w[:, :2] = 1
        w[:, 2:4] = 3
        w[:, 4:6] = 2
        w[:, 6:8] = 4
        x = torch.tensor([[10.,10.,1.,1.,1.,1.,1.,1.],
                          [1.,1.,1.,1.,1.,1.,1.,4.]])
        engine = WeightAwareLattice(w, 2)
        result = engine(x, 0.25)
        self.assertEqual(result.selected_cells.shape, (2,1))
        self.assertEqual(result.scores.shape, (2,4))
        self.assertNotEqual(result.selected_cells[0].item(), result.selected_cells[1].item())

    def test_invalid_arguments(self):
        with self.assertRaises(ValueError): WeightAwareLattice(torch.randn(3,7), 2)
        engine = WeightAwareLattice(torch.randn(3,8), 2)
        with self.assertRaises(ValueError): engine(torch.randn(8), 0.0)
        with self.assertRaises(ValueError): engine(torch.randn(7), 0.5)

if __name__ == "__main__":
    unittest.main()

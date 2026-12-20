import unittest
import torch

from interaction_lattice import InteractionLattice


class InteractionLatticeTests(unittest.TestCase):
    def test_cross_cell_reinforcement_and_cancellation_change_choice(self):
        # Four one-feature cells contribute [10,0], [-9,0], [0,2], [0,0].
        # Their sum is [1,2]. Keeping cell 3 (index 2) best preserves the
        # complete output, although cell 0 has by far the largest norm.
        weight = torch.tensor([[10.0, -9.0, 0.0, 0.0],
                               [0.0, 0.0, 2.0, 0.0]])
        projection = torch.eye(2)
        selector = InteractionLattice(weight, tile_in=1, projection=projection)
        x = torch.ones(4)
        result = selector(x, active_fraction=0.25)
        self.assertEqual(result.selected_cells.tolist(), [[2]])
        dense = weight @ x
        self.assertLess(torch.linalg.vector_norm(dense - result.output).item(), 1.01)
        self.assertAlmostEqual(result.mac_fraction, 0.25)

    def test_full_budget_is_exact(self):
        torch.manual_seed(9)
        weight = torch.randn(12, 16)
        x = torch.randn(3, 16)
        selector = InteractionLattice(weight, tile_in=4, sketch_dim=5)
        result = selector(x, active_fraction=1.0)
        torch.testing.assert_close(result.output, x @ weight.T)
        self.assertEqual(result.selected_cells.shape, (3, 4))

    def test_routes_are_token_dependent(self):
        # Cell contributions are basis directions; token-dependent amplitudes
        # should produce different best single-cell choices.
        weight = torch.tensor([[1., 0., 0., 0.],
                               [0., 1., 0., 0.]])
        selector = InteractionLattice(weight, tile_in=1, projection=torch.eye(2))
        x = torch.tensor([[8., 1., 0., 0.], [1., 8., 0., 0.]])
        result = selector(x, active_fraction=0.25)
        self.assertEqual(result.selected_cells[:, 0].tolist(), [0, 1])

    def test_invalid_geometry_and_projection(self):
        with self.assertRaises(ValueError):
            InteractionLattice(torch.randn(3, 7), tile_in=2)
        with self.assertRaises(ValueError):
            InteractionLattice(torch.randn(3, 8), tile_in=2,
                               projection=torch.randn(4, 5))


if __name__ == "__main__":
    unittest.main()

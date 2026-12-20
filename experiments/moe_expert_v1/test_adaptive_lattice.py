import unittest
import torch
from adaptive_lattice import adaptive_lattice_matmul

class AdaptiveLatticeTests(unittest.TestCase):
    def test_all_cells_matches_dense_exactly(self):
        torch.manual_seed(10)
        w=torch.randn(13,24); x=torch.randn(5,24)
        got=adaptive_lattice_matmul(w,x,4,1.0)
        torch.testing.assert_close(got.output,x@w.T)
        self.assertEqual(got.mac_fraction,1.0)

    def test_selects_high_energy_cells_per_token(self):
        w=torch.eye(8); x=torch.tensor([[1.,0,0,0,0,0,0,0],[0,0,0,0,0,0,0,3.]])
        got=adaptive_lattice_matmul(w,x,2,0.25)
        self.assertEqual(got.selected_cells.tolist(),[[0],[3]])
        torch.testing.assert_close(got.output,x)
        self.assertAlmostEqual(got.mac_fraction,0.25)

    def test_sparse_compute_accounting(self):
        torch.manual_seed(2)
        w=torch.randn(16,32); x=torch.randn(4,32)
        got=adaptive_lattice_matmul(w,x,4,0.5)
        self.assertTrue(torch.isfinite(got.output).all())
        self.assertLess(got.executed_macs,got.dense_macs)
        self.assertAlmostEqual(got.mac_fraction,0.5)

    def test_zero_input_ties_are_deterministic(self):
        w=torch.randn(3,12); x=torch.zeros(12)
        a=adaptive_lattice_matmul(w,x,3,0.5)
        b=adaptive_lattice_matmul(w,x,3,0.5)
        self.assertEqual(a.selected_cells.tolist(),[[0,1]])
        self.assertEqual(a.selected_cells.tolist(),b.selected_cells.tolist())
        torch.testing.assert_close(a.output,torch.zeros(3))

    def test_invalid_geometry_and_fraction(self):
        w=torch.randn(4,10); x=torch.randn(10)
        with self.assertRaises(ValueError): adaptive_lattice_matmul(w,x,3)
        with self.assertRaises(ValueError): adaptive_lattice_matmul(w,x,2,0.0)

if __name__ == "__main__": unittest.main()

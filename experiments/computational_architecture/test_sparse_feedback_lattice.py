import unittest

import numpy as np

from nonlinear_feedback_lattice import make_ring_lattice
from sparse_feedback_lattice import (
    solve_sparse, sparse_step, to_csr, run_experiment,
)


class SparseFeedbackTests(unittest.TestCase):
    def test_csr_step_matches_dense_step(self):
        g = make_ring_lattice(11, local_radius=2, coupling=0.7, seed=8)
        row_ptr, col_idx, values = to_csr(g)
        rng = np.random.default_rng(9)
        state = rng.standard_normal((4, 11), dtype=np.float32)
        drive = rng.standard_normal((4, 11), dtype=np.float32)
        dense = np.tanh(state @ g.T + drive)
        sparse = sparse_step(state, row_ptr, col_idx, values, drive)
        np.testing.assert_allclose(sparse, dense, atol=2e-7, rtol=2e-6)

    def test_sparse_fixed_point_matches_dense(self):
        g = make_ring_lattice(10, local_radius=1, coupling=0.65, seed=3)
        row_ptr, col_idx, values = to_csr(g)
        drive = np.random.default_rng(4).standard_normal((2, 10), dtype=np.float32)
        dense_state = np.zeros_like(drive)
        for _ in range(100):
            updated = np.tanh(dense_state @ g.T + drive)
            if np.max(np.abs(updated - dense_state)) <= 1e-6:
                dense_state = updated
                break
            dense_state = updated
        sparse_state, _, residual = solve_sparse(
            g, row_ptr, col_idx, values, drive, tolerance=1e-6
        )
        self.assertLessEqual(residual, 1e-6)
        np.testing.assert_allclose(sparse_state, dense_state, atol=2e-6, rtol=2e-6)

    def test_sparse_accounting_and_output(self):
        r = run_experiment(batch=2, input_dim=7, state_dim=8,
                           output_dim=3, local_radius=1,
                           tolerance=1e-5, repeats=2)
        self.assertLess(r.edges, 8 * 8)
        self.assertLess(r.sparse_macs, r.dense_macs)
        self.assertLess(r.dense_sparse_max_error, 1e-4)
        self.assertGreater(r.csr_bytes, 0)


if __name__ == "__main__":
    unittest.main()

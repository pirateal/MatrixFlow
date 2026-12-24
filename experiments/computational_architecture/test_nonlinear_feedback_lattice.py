import unittest

import numpy as np

from nonlinear_feedback_lattice import (
    make_ring_lattice, solve_fixed_point, run_experiment,
)


class NonlinearFeedbackTests(unittest.TestCase):
    def test_contractive_ring_converges_to_fixed_point(self):
        g = make_ring_lattice(12, local_radius=2, coupling=0.8)
        drive = np.random.default_rng(2).standard_normal((3, 12), dtype=np.float32)
        # Float32 iteration has a practical residual floor near machine epsilon.
        state, iterations, residual = solve_fixed_point(g, drive, 2e-7)
        next_state = np.tanh(state @ g.T + drive)
        self.assertGreater(iterations, 0)
        self.assertLessEqual(residual, 2e-7)
        np.testing.assert_allclose(state, next_state, atol=2.1e-7, rtol=0)

    def test_noncontractive_matrix_is_rejected(self):
        g = np.eye(4, dtype=np.float32) * 1.01
        drive = np.ones((2, 4), dtype=np.float32)
        with self.assertRaisesRegex(ValueError, "requires"):
            solve_fixed_point(g, drive)

    def test_accounting_and_reference_error(self):
        r = run_experiment(batch=2, input_dim=7, state_dim=8,
                           output_dim=3, local_radius=1,
                           tolerance=1e-5, repeats=2)
        self.assertEqual(r.input_projection_macs, 2 * 8 * 7)
        self.assertEqual(r.recurrent_macs_per_iteration, 2 * 8 * 8)
        self.assertEqual(r.readout_macs, 2 * 3 * 8)
        self.assertEqual(
            r.total_macs,
            2 * 8 * 7 + r.iterations * 2 * 8 * 8 + 2 * 3 * 8,
        )
        self.assertLess(r.max_reference_output_error, 1e-4)
        self.assertLess(r.spectral_norm_g, 1.0)


if __name__ == "__main__":
    unittest.main()

import unittest

import numpy as np

from cross_lattice_4d import (
    dense_apply, factorized_apply, materialize_tensor, run_experiment,
)


class CrossLatticeTests(unittest.TestCase):
    def test_factorized_projection_matches_dense_4d_contraction(self):
        rng = np.random.default_rng(91)
        a = rng.standard_normal((5, 2), dtype=np.float32)
        core = rng.standard_normal((2, 7, 3, 4), dtype=np.float32)
        x = rng.standard_normal((6, 7, 4), dtype=np.float32)
        tensor = materialize_tensor(a, core)
        np.testing.assert_allclose(
            factorized_apply(a, core, x), dense_apply(tensor, x),
            rtol=3e-5, atol=3e-4,
        )

    def test_reported_cost_counts(self):
        r = run_experiment(
            output_cells=5, input_cells=7, output_local=3,
            input_local=4, rank=2, batch=6, repeats=2,
        )
        self.assertEqual(r.dense_macs, 6 * 5 * 7 * 3 * 4)
        self.assertEqual(r.factorized_macs, 6 * 2 * 7 * 3 * 4 + 6 * 5 * 2 * 3)
        self.assertEqual(r.dense_elements, 5 * 7 * 3 * 4)
        self.assertEqual(r.factor_elements, 5 * 2 + 2 * 7 * 3 * 4)
        self.assertLess(r.max_abs_error, 3e-4)

    def test_rank_constraint(self):
        with self.assertRaises(ValueError):
            run_experiment(output_cells=2, rank=3, repeats=1)


if __name__ == "__main__":
    unittest.main()

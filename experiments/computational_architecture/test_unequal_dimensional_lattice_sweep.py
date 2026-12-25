import unittest

import numpy as np

from unequal_dimensional_lattice_sweep import SHAPES, run_case


class UnequalDimensionalLatticeTests(unittest.TestCase):
    def test_unequal_2d_through_5d_linear_and_nonlinear_exactness(self):
        for dimensions in (2, 3, 4, 5):
            out_outer, in_outer, out_local, in_local, _ = SHAPES[dimensions]
            self.assertNotEqual(out_outer, in_outer)
            self.assertNotEqual(out_local, in_local)
            for variant in ("linear", "nonlinear_cross_gate"):
                with self.subTest(dimensions=dimensions, variant=variant):
                    result = run_case(dimensions, variant, repeats=1)
                    self.assertTrue(result.exact_match)
                    self.assertEqual(result.tensor_order, 4 * dimensions)
                    self.assertGreater(result.arithmetic_ratio, 1.0)
                    self.assertGreater(result.storage_ratio, 1.0)
                    self.assertEqual(len(result.checksum), 64)
                    self.assertGreaterEqual(result.apply_speedup, 0.0)
                    self.assertAlmostEqual(result.measured_speedup, result.dense_end_to_end_ms / result.factorized_end_to_end_ms, places=6)

    def test_invalid_dimension_and_variant_are_rejected(self):
        with self.assertRaises(ValueError):
            run_case(6, "linear", repeats=1)
        with self.assertRaises(ValueError):
            run_case(2, "unknown", repeats=1)


if __name__ == "__main__":
    unittest.main()

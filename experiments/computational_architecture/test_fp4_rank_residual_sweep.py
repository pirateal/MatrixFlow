import unittest

from fp4_rank_residual_sweep import run_case


class RankResidualSweepTests(unittest.TestCase):
    def test_exact_factor_and_int4_residual_reconstruction(self):
        cases = (
            (2, 2, 0.0),
            (3, 4, 0.01),
            (5, 3, 0.05),
        )
        for dimensions, rank, density in cases:
            with self.subTest(dimensions=dimensions, rank=rank, density=density):
                result = run_case(dimensions, rank, density, repeats=1)
                self.assertTrue(result.exact_weight_reconstruction)
                self.assertTrue(result.exact_output_match)
                self.assertTrue(result.residual_coordinates_included)
                self.assertFalse(result.factor_creation_included_in_apply)
                self.assertGreater(result.storage_ratio, 1.0)
                self.assertGreater(result.arithmetic_ratio, 1.0)
                self.assertGreater(result.measured_speedup, 0.0)
                self.assertEqual(len(result.checksum), 64)
                self.assertEqual(result.residual_nonzeros, round(
                    result.output_elements * result.input_elements * density
                ))

    def test_invalid_rank_and_density_are_rejected(self):
        with self.assertRaises(ValueError):
            run_case(2, 100, 0.0, repeats=1)
        with self.assertRaises(ValueError):
            run_case(2, 2, 0.5, repeats=1)


if __name__ == "__main__":
    unittest.main(verbosity=2)

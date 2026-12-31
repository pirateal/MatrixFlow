import hashlib
import unittest

from weighted_4d_reference import (
    GF16_MUL, deterministic_fixture, gf16_mul, run_weighted_4d_reference, sbox,
)

class Weighted4DReferenceTests(unittest.TestCase):
    # Golden fixture locks global-coordinate wrapping and recurrence ordering.
    def test_field_table_is_closed_and_matches_scalar_multiply(self):
        for a in range(16):
            for b in range(16):
                self.assertEqual(GF16_MUL[a][b], gf16_mul(a, b))
                self.assertLessEqual(GF16_MUL[a][b], 15)

    def test_sbox_is_a_permutation(self):
        self.assertEqual(sorted(sbox(x) for x in range(16)), list(range(16)))

    def test_zero_iterations_preserves_state(self):
        state, inputs = deterministic_fixture(2)
        self.assertEqual(run_weighted_4d_reference(state, inputs, 2, 0), state)

    def test_deterministic_side_two_two_step_golden_digest(self):
        state, inputs = deterministic_fixture(2)
        result = run_weighted_4d_reference(state, inputs, 2, 2)
        digest = hashlib.sha256(bytes(result)).hexdigest()
        self.assertEqual(digest, "e655d17e4b3afa6fe6fe75ee229301306f254667a3339c5610330f13eae87bb3")

    def test_side_three_torus_boundary_fixture_is_repeatable(self):
        # Side three removes the side-two positive/negative tile-neighbour alias.
        state, inputs = deterministic_fixture(3)
        first = run_weighted_4d_reference(state, inputs, 3, 1)
        second = run_weighted_4d_reference(state, inputs, 3, 1)
        self.assertEqual(first, second)
        self.assertEqual(len(first), 2 * 3 * 2 * 3 * 4 * 3 * 4 * 3)
        self.assertTrue(all(0 <= value <= 15 for value in first))

    def test_invalid_dimensions_and_symbols_are_rejected(self):
        with self.assertRaises(ValueError):
            run_weighted_4d_reference([], [], 1, 1)
        with self.assertRaises(ValueError):
            run_weighted_4d_reference([0], [0], 2, 1)

if __name__ == "__main__":
    unittest.main()
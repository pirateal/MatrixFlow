import random
import unittest

from fp4_bridge import (
    LANES, add_batch, add_planes, transpose_from_planes, transpose_to_planes,
)


class FP4BridgeTests(unittest.TestCase):
    def test_all_digit_pairs_and_both_carry_inputs(self):
        # Exhaustive 60 x 60 x 2 states, broadcast each state over 64 lanes.
        for a in range(60):
            for b in range(60):
                for carry in (0, 1):
                    result, carries = add_batch(
                        (a,) * LANES, (b,) * LANES, (carry,) * LANES
                    )
                    total = a + b + carry
                    self.assertEqual(result, (total % 60,) * LANES)
                    self.assertEqual(carries, (total // 60,) * LANES)

    def test_all_digits_transpose_round_trip(self):
        values = tuple(i % 60 for i in range(LANES))
        self.assertEqual(transpose_from_planes(transpose_to_planes(values)), values)

    def test_random_independent_lanes(self):
        rng = random.Random(0x60F04)
        for _ in range(500):
            a = tuple(rng.randrange(60) for _ in range(LANES))
            b = tuple(rng.randrange(60) for _ in range(LANES))
            ci = tuple(rng.randrange(2) for _ in range(LANES))
            got, carry = add_batch(a, b, ci)
            expected = tuple((x + y + c) % 60 for x, y, c in zip(a, b, ci))
            expected_carry = tuple((x + y + c) // 60 for x, y, c in zip(a, b, ci))
            self.assertEqual(got, expected)
            self.assertEqual(carry, expected_carry)

    def test_reserved_codes_rejected(self):
        for digit in (60, 61, 62, 63):
            values = [0] * LANES
            values[17] = digit
            with self.assertRaises(ValueError):
                transpose_to_planes(values)

    def test_invalid_masks_rejected(self):
        with self.assertRaises(ValueError):
            add_planes((0,) * 6, (0,) * 6, 1 << 64)
        with self.assertRaises(ValueError):
            transpose_from_planes((0, 0, 0, 0, 0, 1 << 64))


if __name__ == "__main__":
    unittest.main()

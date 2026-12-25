import unittest
from itertools import product

from matrixflow_fp4_dot16_reference import (
    E2M1_MAGNITUDES,
    decode_e2m1,
    dot16,
    encode_e2m1,
    round_accumulator_q2,
)


class MatrixFlowFP4E2M1Tests(unittest.TestCase):
    def test_all_sixteen_codes_decode_and_round_trip(self):
        expected = (0, 1, 2, 3, 4, 6, 8, 12)
        for code, magnitude in enumerate(expected):
            self.assertEqual(decode_e2m1(code), magnitude)
            self.assertEqual(decode_e2m1(code | 0x8), -magnitude)
        for magnitude in E2M1_MAGNITUDES:
            self.assertEqual(decode_e2m1(encode_e2m1(magnitude)), magnitude)
            if magnitude:
                self.assertEqual(decode_e2m1(encode_e2m1(magnitude, True)), -magnitude)
        self.assertEqual(encode_e2m1(0, True), 0)

    def test_nearest_ties_even_rounding_boundaries(self):
        expected = {
            1: 0x0,   # halfway between zero and minimum subnormal
            3: 0x2,   # halfway between 0.5 and 1.0
            5: 0x2,   # halfway between 1.0 and 1.5
            7: 0x4,   # halfway between 1.5 and 2.0
            10: 0x4,  # halfway between 2.0 and 3.0
            14: 0x6,  # halfway between 3.0 and 4.0
            20: 0x6,  # halfway between 4.0 and 6.0
        }
        for accumulator, encoded in expected.items():
            with self.subTest(accumulator=accumulator):
                result, _, _, _ = round_accumulator_q2(accumulator)
                self.assertEqual(result, encoded)

    def test_sign_overflow_inexact_and_underflow_flags(self):
        result, overflow, inexact, underflow = round_accumulator_q2(24)
        self.assertEqual(result, 0x7)
        self.assertFalse(overflow)
        self.assertFalse(inexact)
        self.assertFalse(underflow)

        result, overflow, inexact, underflow = round_accumulator_q2(25)
        self.assertEqual(result, 0x7)
        self.assertTrue(overflow)
        self.assertTrue(inexact)
        self.assertFalse(underflow)

        result, overflow, inexact, underflow = round_accumulator_q2(1)
        self.assertEqual(result, 0x0)
        self.assertFalse(overflow)
        self.assertTrue(inexact)
        self.assertTrue(underflow)

        negative, *_ = round_accumulator_q2(-24)
        self.assertEqual(negative, 0xF)

    def test_dot16_accumulates_products_before_rounding(self):
        # 16 * (0.5 * 0.5) = 4.0 exactly. Rounding each product to FP4
        # first would turn every 0.25 product into zero.
        result = dot16((0x1,) * 16, (0x1,) * 16)
        self.assertEqual(result.accum_q2, 16)
        self.assertEqual(result.fp4_result, 0x6)
        self.assertFalse(result.overflow)
        self.assertFalse(result.inexact)
        self.assertFalse(result.underflow)

    def test_signed_products_cancel_exactly(self):
        activations = (0x1, 0x9) + (0x0,) * 14
        weights = (0x1, 0x1) + (0x0,) * 14
        result = dot16(activations, weights)
        self.assertEqual(result.accum_q2, 0)
        self.assertEqual(result.fp4_result, 0)
        self.assertFalse(result.inexact)

    def test_rejects_wrong_vector_sizes_and_invalid_codes(self):
        with self.assertRaises(ValueError):
            dot16((0,) * 15, (0,) * 16)
        with self.assertRaises(ValueError):
            decode_e2m1(16)
        with self.assertRaises(ValueError):
            encode_e2m1(5)


if __name__ == "__main__":
    unittest.main()

import random
import unittest
from fractions import Fraction
from s60 import (S60Number, add_digits, decode_fp4_digit, decode_integer,
                divide_to_precision, encode_fp4_digit, encode_integer,
                matrix_multiply, multiply_digits, regular_reciprocal,
                subtract_digits)

class SexagesimalTests(unittest.TestCase):
    def test_all_single_digit_pairs(self):
        for a in range(60):
            for b in range(60):
                self.assertEqual(decode_integer(add_digits((a,), (b,))), a+b)
                self.assertEqual(decode_integer(multiply_digits((a,), (b,))), a*b)
                if a >= b:
                    self.assertEqual(decode_integer(subtract_digits((a,), (b,))), a-b)

    def test_integer_round_trip(self):
        rng = random.Random(17)
        values = [0, 1, 59, 60, 61, 3599, 3600, 60**6-1, 2**63-1]
        values += [rng.randrange(0, 2**63) for _ in range(500)]
        for value in values:
            self.assertEqual(decode_integer(encode_integer(value)), value)

    def test_random_multidigit_arithmetic(self):
        rng = random.Random(20261231)
        for _ in range(5000):
            a, b = rng.randrange(60**5), rng.randrange(60**5)
            da, db = encode_integer(a), encode_integer(b)
            self.assertEqual(decode_integer(add_digits(da, db)), a+b)
            self.assertEqual(decode_integer(multiply_digits(da, db)), a*b)
            if a >= b:
                self.assertEqual(decode_integer(subtract_digits(da, db)), a-b)

    def test_fp4_pair_encoding_exhaustive(self):
        for digit in range(60):
            self.assertEqual(decode_fp4_digit(*encode_fp4_digit(digit)), digit)
        for invalid in range(60, 256):
            with self.assertRaises(ValueError):
                decode_fp4_digit(invalid >> 4, invalid & 15)

    def test_fixed_point_exact_arithmetic(self):
        a, b = S60Number(1, 1), S60Number(30, 1)
        self.assertEqual((a+b).fraction, Fraction(31,60))
        self.assertEqual((b*b).fraction, Fraction(1,4))
        self.assertEqual((b-a).fraction, Fraction(29,60))

    def test_reciprocal_termination(self):
        for d in (2,3,5,8,12,48):
            self.assertEqual(regular_reciprocal(d).fraction, Fraction(1,d))
        for d in (7,11,13,17,49):
            self.assertIsNone(regular_reciprocal(d))

    def test_division_precision(self):
        result = divide_to_precision(S60Number(1), S60Number(7), 8)
        self.assertLessEqual(result.fraction, Fraction(1,7))
        self.assertLess(Fraction(1,7)-result.fraction, Fraction(1,60**8))

    def test_matrix_multiplication(self):
        a = [[S60Number(1),S60Number(2)],[S60Number(3),S60Number(4)]]
        b = [[S60Number(5),S60Number(6)],[S60Number(7),S60Number(8)]]
        result = matrix_multiply(a,b)
        self.assertEqual([[x.fraction for x in row] for row in result],
                         [[Fraction(19),Fraction(22)],[Fraction(43),Fraction(50)]])

if __name__ == "__main__":
    unittest.main(verbosity=2)

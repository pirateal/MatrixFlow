"""Independent exhaustive checks for the recovered weighted-4D GF(16) primitives.

This test intentionally does not import the historical C++ translation unit.
"""
import unittest

MASK = 0xF
POLY = 0x13


def gf16_mul(a, b):
    out = 0
    for _ in range(4):
        if b & 1:
            out ^= a
        b >>= 1
        a <<= 1
        if a & 0x10:
            a ^= POLY
    return out & MASK


def sbox_scalar(x):
    inverse = 0
    if x:
        inverse = next(y for y in range(1, 16) if gf16_mul(x, y) == 1)
    return (((inverse << 1) | (inverse >> 3)) ^ 9) & MASK


def sbox_anf(x):
    b = [(x >> i) & 1 for i in range(4)]
    x0, x1, x2, x3 = b
    x01, x02, x12 = x0 & x1, x0 & x2, x1 & x2
    x03, x13, x23 = x0 & x3, x1 & x3, x2 & x3
    x012, x013, x023, x123 = x01 & x2, x01 & x3, x02 & x3, x12 & x3
    y0 = 1 ^ x1 ^ x2 ^ x3 ^ x03 ^ x13 ^ x23 ^ x123
    y1 = x0 ^ x1 ^ x2 ^ x02 ^ x12 ^ x012 ^ x3 ^ x123
    y2 = x01 ^ x02 ^ x12 ^ x3 ^ x13 ^ x013
    y3 = 1 ^ x01 ^ x2 ^ x02 ^ x3 ^ x03 ^ x023
    return y0 | (y1 << 1) | (y2 << 2) | (y3 << 3)


def sbox_anf_shared(x):
    x0, x1, x2, x3 = ((x >> i) & 1 for i in range(4))
    x01, x02, x12 = x0 & x1, x0 & x2, x1 & x2
    x03, x13, x23 = x0 & x3, x1 & x3, x2 & x3
    x012, x013, x023, x123 = x01 & x2, x01 & x3, x02 & x3, x12 & x3
    z0 = x2 ^ x3
    z1 = 1 ^ x03
    z2 = x1 ^ x123
    z3 = z0 ^ z1
    z4 = x02 ^ x12
    y0 = x13 ^ x23 ^ z2 ^ z3
    y1 = x0 ^ x012 ^ z0 ^ z2 ^ z4
    y2 = x01 ^ x013 ^ x13 ^ x3 ^ z4
    y3 = x01 ^ x02 ^ x023 ^ z3
    return y0 | (y1 << 1) | (y2 << 2) | (y3 << 3)

def coefficient_formula(a, b, c, d, direction):
    return 1 + ((3*a + 5*b + 7*c + 11*d + 2*direction) % 15)


def coefficient_residue(a, b, c, d, direction):
    residue = (3*a + 5*b + 7*c + 11*d) % 15
    return 1 + ((residue + 2*direction) % 15)


class GF16SemanticsTests(unittest.TestCase):
    def test_field_multiplication_all_256_pairs(self):
        for a in range(16):
            for b in range(16):
                self.assertEqual(gf16_mul(a, b), gf16_mul(b, a))
                self.assertLessEqual(gf16_mul(a, b), 15)
                for c in range(16):
                    self.assertEqual(gf16_mul(a, b ^ c), gf16_mul(a, b) ^ gf16_mul(a, c))
        for a in range(16):
            self.assertEqual(gf16_mul(a, 0), 0)
            self.assertEqual(gf16_mul(a, 1), a)

    def test_field_associativity_all_4096_triples(self):
        for a in range(16):
            for b in range(16):
                for c in range(16):
                    self.assertEqual(gf16_mul(gf16_mul(a, b), c),
                                     gf16_mul(a, gf16_mul(b, c)))

    def test_all_nonzero_elements_have_inverses(self):
        for a in range(1, 16):
            self.assertTrue(any(gf16_mul(a, b) == 1 for b in range(1, 16)))

    def test_all_sbox_forms_match_for_all_16_inputs(self):
        for x in range(16):
            expected = sbox_scalar(x)
            self.assertEqual(sbox_anf(x), expected, ("direct ANF", x))
            self.assertEqual(sbox_anf_shared(x), expected, ("shared ANF", x))

    def test_coefficient_residue_table_matches_formula(self):
        # Include coordinates beyond the 15-entry residue period.
        for a in range(31):
            for b in range(17):
                for c in range(19):
                    for d in range(23):
                        for direction in range(8):
                            self.assertEqual(
                                coefficient_residue(a, b, c, d, direction),
                                coefficient_formula(a, b, c, d, direction),
                            )


if __name__ == "__main__":
    unittest.main()

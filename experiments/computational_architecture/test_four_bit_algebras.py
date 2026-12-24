import unittest

import numpy as np

from four_bit_algebras import (
    bitwise_and, bitwise_xor, build_tables, gf16_mul,
    validate_algebras, z16_add, z16_mul,
)


class FourBitAlgebraTests(unittest.TestCase):
    def test_exhaustive_table_shapes_and_ranges(self):
        tables = build_tables()
        self.assertEqual(set(tables), {"z16_add", "z16_mul", "xor", "and", "gf16_mul"})
        for table in tables.values():
            self.assertEqual(table.shape, (16, 16))
            self.assertTrue(np.all(table <= 15))

    def test_algebra_identities(self):
        report = validate_algebras()
        self.assertEqual(report.gf16_nonzero_inverses, 15)
        self.assertEqual(report.z16_nonzero_units, 8)
        self.assertEqual(report.z16_add_identity, 0)
        self.assertEqual(report.z16_mul_identity, 1)
        self.assertEqual(report.gf16_mul_identity, 1)

    def test_operators_are_not_interchangeable(self):
        self.assertEqual(z16_add(15, 1), 0)
        self.assertEqual(bitwise_xor(15, 1), 14)
        self.assertEqual(z16_mul(3, 6), 2)
        self.assertEqual(bitwise_and(3, 6), 2)
        self.assertNotEqual(gf16_mul(3, 6), z16_mul(3, 6))

    def test_gf16_nonzero_elements_have_inverses(self):
        for a in range(1, 16):
            self.assertTrue(any(gf16_mul(a, b) == 1 for b in range(1, 16)))

    def test_invalid_symbols_rejected(self):
        with self.assertRaises(ValueError):
            z16_add(16, 0)
        with self.assertRaises(ValueError):
            gf16_mul(-1, 2)


if __name__ == "__main__":
    unittest.main()

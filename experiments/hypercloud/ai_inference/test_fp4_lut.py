"""Deterministic acceptance tests for the MatrixFlow FP4 LUT task."""
import unittest
from fp4_lut import apply_lut, truth_table, compose_unary

class FP4LUTTests(unittest.TestCase):
    def test_all_16_tables_all_256_packed_input_pairs(self):
        for table in range(16):
            for a in range(16):
                for b in range(16):
                    expected = 0
                    for lane in range(4):
                        index = (((a >> lane) & 1) << 1) | ((b >> lane) & 1)
                        expected |= ((table >> index) & 1) << lane
                    self.assertEqual(apply_lut(table, a, b), expected,
                                     (table, a, b, expected))

    def test_known_boolean_functions(self):
        self.assertEqual(truth_table(lambda a,b: a and b), 0b1000)
        self.assertEqual(truth_table(lambda a,b: a or b), 0b1110)
        self.assertEqual(truth_table(lambda a,b: a ^ b), 0b0110)
        self.assertEqual(truth_table(lambda a,b: not (a and b)), 0b0111)

    def test_truth_table_rejects_non_binary_outputs(self):
        for value in (2, -1, "1", None):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    truth_table(lambda a,b,v=value: v)

    def test_unary_composition_exhaustive(self):
        for first in range(16):
            for second in range(16):
                result = compose_unary(first, second)
                for x in (0, 1):
                    y = (first >> x) & 1
                    expected = (second >> y) & 1
                    self.assertEqual((result >> x) & 1, expected)

    def test_invalid_types_and_ranges(self):
        for bad in (True, -1, 16, 1.5, "1"):
            with self.subTest(bad=bad):
                with self.assertRaises((TypeError, ValueError)):
                    apply_lut(bad, 0, 0)
                with self.assertRaises((TypeError, ValueError)):
                    apply_lut(0, bad, 0)
                with self.assertRaises((TypeError, ValueError)):
                    apply_lut(0, 0, bad)
                with self.assertRaises((TypeError, ValueError)):
                    compose_unary(bad, 0)
        with self.assertRaises(TypeError):
            truth_table(42)

if __name__ == "__main__":
    unittest.main()

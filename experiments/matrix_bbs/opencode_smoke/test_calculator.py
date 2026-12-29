"""Acceptance tests for the disposable OpenCode coding task."""
import unittest

from calculator import add


class CalculatorTests(unittest.TestCase):
    def test_positive_integers(self):
        self.assertEqual(add(19, 23), 42)

    def test_negative_and_positive(self):
        self.assertEqual(add(-7, 12), 5)

    def test_zero(self):
        self.assertEqual(add(0, 0), 0)


if __name__ == "__main__":
    unittest.main()

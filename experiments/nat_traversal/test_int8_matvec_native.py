#!/usr/bin/env python3
"""Tests for the optional native signed-INT8 MatrixFlow CPU kernel."""
from __future__ import annotations

import os
import unittest

from cluster_worker import compute_int8_matvec, load_native_matvec


class NativeMatVecTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kernel, cls.library = load_native_matvec()
        if cls.kernel is None:
            raise RuntimeError(
                "MFRC_MATVEC_LIB must point to the compiled native kernel for this test"
            )

    def test_signed_values_match_python_reference(self):
        rows, columns = 4, 5
        matrix = [
            -8, 3, 4, -1, 7,
            7, -2, 6, 5, -3,
            -1, -3, 5, 0, 2,
            0, 2, -7, 11, -9,
        ]
        vector = [-4, 3, 2, -5, 6]
        matrix_raw = bytes(value & 0xFF for value in matrix)
        vector_raw = bytes(value & 0xFF for value in vector)

        actual, backend = compute_int8_matvec(
            matrix_raw, vector_raw, rows, columns, self.kernel
        )
        expected = [
            sum(matrix[row * columns + col] * vector[col] for col in range(columns))
            for row in range(rows)
        ]

        self.assertEqual(backend, "native-c")
        self.assertEqual(actual, expected)

    def test_extreme_int8_values_accumulate_without_int32_overflow(self):
        rows, columns = 2, 1024
        matrix = [127 if index % 2 else -128 for index in range(rows * columns)]
        vector = [-128 if index % 3 else 127 for index in range(columns)]
        matrix_raw = bytes(value & 0xFF for value in matrix)
        vector_raw = bytes(value & 0xFF for value in vector)

        actual, backend = compute_int8_matvec(
            matrix_raw, vector_raw, rows, columns, self.kernel
        )
        expected = [
            sum(matrix[row * columns + col] * vector[col] for col in range(columns))
            for row in range(rows)
        ]

        self.assertEqual(backend, "native-c")
        self.assertEqual(actual, expected)
        self.assertTrue(all(isinstance(value, int) for value in actual))


if __name__ == "__main__":
    unittest.main(verbosity=2)

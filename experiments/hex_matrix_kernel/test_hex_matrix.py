import unittest
from hex_matrix import HexMatrix


class HexMatrixKernelTests(unittest.TestCase):
    def test_all_symbol_pairs_for_z16_add_and_multiply(self):
        for a in range(16):
            for b in range(16):
                left = HexMatrix.from_rows([[a]])
                right = HexMatrix.from_rows([[b]])
                self.assertEqual(left.add(right).at(0, 0), (a + b) & 15)
                self.assertEqual(left.multiply_elementwise(right).at(0, 0),
                                 (a * b) & 15)
                self.assertEqual(left.xor(right).at(0, 0), a ^ b)

    def test_matrix_product_and_transpose(self):
        a = HexMatrix.from_rows([[1, 2, 15], [4, 5, 6]])
        b = HexMatrix.from_rows([[3, 1], [7, 2], [8, 9]])
        self.assertEqual(a.matmul(b).to_rows(),
                         (((3 + 14 + 120) & 15, (1 + 4 + 135) & 15),
                          ((12 + 35 + 48) & 15, (4 + 10 + 54) & 15)))
        self.assertEqual(a.transpose().to_rows(), ((1, 4), (2, 5), (15, 6)))

    def test_hexadecimal_render_and_scalar_transform(self):
        a = HexMatrix.from_rows([[0, 10, 15], [1, 2, 3]])
        self.assertEqual(a.to_hex_rows(), ("0AF", "123"))
        self.assertEqual(a.add_scalar(1).to_hex_rows(), ("1B0", "234"))

    def test_invalid_symbols_shapes_and_dimensions(self):
        with self.assertRaises(ValueError):
            HexMatrix.from_rows([[0, 16]])
        with self.assertRaises(ValueError):
            HexMatrix.from_rows([[1, 2], [3]])
        with self.assertRaises(ValueError):
            HexMatrix.from_rows([[1]]).matmul(HexMatrix.from_rows([[1, 2]]))
        with self.assertRaises(IndexError):
            HexMatrix.from_rows([[1]]).at(1, 0)


if __name__ == "__main__":
    unittest.main()

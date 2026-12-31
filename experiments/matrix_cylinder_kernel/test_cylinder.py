import unittest
from cylinder import CylinderMatrix


class MatrixCylinderTests(unittest.TestCase):
    def test_periodic_circumference_and_open_axis(self):
        c = CylinderMatrix.from_rows([[1, 2, 3, 4], [5, 6, 7, 8]])
        n = c.neighbors(0, 0)
        self.assertIsNone(n["north"])
        self.assertEqual(n["east"], (0, 1))
        self.assertEqual(n["west"], (0, 3))
        self.assertEqual(n["south"], (1, 0))
        self.assertIsNone(c.neighbors(1, 2)["south"])

    def test_index_round_trip(self):
        c = CylinderMatrix.from_rows([[0, 1, 2], [3, 4, 5]])
        for r in range(c.rows):
            for col in range(c.cols):
                self.assertEqual(c.data[c.index(r, col)], c.at(r, col))

    def test_local_stencil_matches_explicit_reference(self):
        c = CylinderMatrix.from_rows([[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]])
        got = c.step(center=2, north=3, east=5, south=7, west=11, bias=13)
        expected = []
        for r in range(c.rows):
            for col in range(c.cols):
                total = 2 * c.at(r, col) + 13
                if r > 0:
                    total += 3 * c.at(r - 1, col)
                total += 5 * c.at(r, (col + 1) % c.cols)
                if r + 1 < c.rows:
                    total += 7 * c.at(r + 1, col)
                total += 11 * c.at(r, (col - 1) % c.cols)
                expected.append(total & 15)
        self.assertEqual(got.data, tuple(expected))

    def test_smallest_valid_circumference(self):
        c = CylinderMatrix.from_rows([[1, 2, 3]])
        self.assertEqual(c.neighbors(0, 0)["west"], (0, 2))
        self.assertEqual(c.neighbors(0, 2)["east"], (0, 0))

    def test_invalid_shapes_and_values(self):
        with self.assertRaises(ValueError):
            CylinderMatrix.from_rows([[1, 2]])
        with self.assertRaises(ValueError):
            CylinderMatrix.from_rows([[1, 16, 2]])
        with self.assertRaises(IndexError):
            CylinderMatrix.from_rows([[1, 2, 3]]).neighbors(-1, 0)


if __name__ == "__main__":
    unittest.main()

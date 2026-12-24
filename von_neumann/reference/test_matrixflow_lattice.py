import unittest
from matrixflow_lattice import build_full_adder_lattice, compose_ripple4


class FullAdderLatticeTests(unittest.TestCase):
    def test_lattice_contains_all_eight_input_coordinates(self):
        lattice = build_full_adder_lattice()
        self.assertEqual(len(lattice.cells), 8)
        self.assertEqual(len(set(lattice.cells)), 8)
        for a in range(2):
            for b in range(2):
                for cin in range(2):
                    total = a + b + cin
                    self.assertEqual(lattice.evaluate(a, b, cin),
                                     (total & 1, (total >> 1) & 1))

    def test_output_planes_match_truth_table(self):
        sum_plane, carry_plane = build_full_adder_lattice().output_planes()
        self.assertEqual(sum_plane, (0, 1, 1, 0, 1, 0, 0, 1))
        self.assertEqual(carry_plane, (0, 0, 0, 1, 0, 1, 1, 1))

    def test_all_four_bit_inputs(self):
        lattice = build_full_adder_lattice()
        for a in range(16):
            for b in range(16):
                for cin in (0, 1):
                    value, carry, path = compose_ripple4(a, b, cin, lattice)
                    expected = a + b + cin
                    self.assertEqual(value, expected & 0xF, (a, b, cin))
                    self.assertEqual(carry, int(expected > 0xF), (a, b, cin))
                    self.assertEqual(len(path), 4)


if __name__ == "__main__":
    unittest.main()

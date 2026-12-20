import unittest
import torch

from fp4_reversible_lattice import (
    transform_axis, inverse_axis, transform_lattice, inverse_lattice,
    pack_nibbles, unpack_nibbles,
)


class FP4ReversibleLatticeTests(unittest.TestCase):
    def test_each_axis_round_trips(self):
        torch.manual_seed(3)
        states = torch.randint(0, 16, (4, 5, 3), dtype=torch.uint8)
        for axis in range(states.ndim):
            encoded = transform_axis(states, axis)
            decoded = inverse_axis(encoded, axis)
            self.assertTrue(torch.equal(decoded, states))

    def test_multiaxis_round_trip(self):
        torch.manual_seed(11)
        states = torch.randint(0, 16, (3, 4, 5, 2), dtype=torch.uint8)
        axes = (2, 0, 3, 1)
        encoded = transform_lattice(states, axes)
        self.assertTrue(torch.equal(inverse_lattice(encoded, axes), states))
        self.assertTrue(torch.all(encoded <= 15))

    def test_neighbour_changes_propagate_but_are_reversible(self):
        a = torch.zeros((2, 3, 4), dtype=torch.uint8)
        b = a.clone()
        b[0, 0, 0] = 7
        ea = transform_lattice(a)
        eb = transform_lattice(b)
        self.assertFalse(torch.equal(ea, eb))
        self.assertTrue(torch.equal(inverse_lattice(eb), b))

    def test_nibble_pack_round_trip_odd_and_even(self):
        for count in (0, 1, 2, 7, 8, 31, 32):
            x = torch.randint(0, 16, (count,), dtype=torch.uint8)
            packed = pack_nibbles(x)
            self.assertTrue(torch.equal(unpack_nibbles(packed, count), x))
            self.assertEqual(packed.numel(), (count + 1) // 2)

    def test_rejects_out_of_range_and_duplicate_axes(self):
        with self.assertRaises(ValueError):
            transform_lattice(torch.tensor([0, 16], dtype=torch.uint8))
        with self.assertRaises(ValueError):
            transform_lattice(torch.zeros((2, 2)), axes=(0, 0))


if __name__ == "__main__":
    unittest.main()

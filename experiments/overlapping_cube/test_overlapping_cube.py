import unittest
from itertools import product

from overlapping_cube import (
    CELL_COUNT, SIDE, STORAGE_BYTES, PackedFP4Cube, cube_orientations,
    inverse_orientation, orient_coordinate, split_hierarchical,
    join_hierarchical, linear_index,
)


class OverlappingCubeTests(unittest.TestCase):
    def test_capacity_and_packing(self):
        cube = PackedFP4Cube.zeroed()
        self.assertEqual(CELL_COUNT, 262144)
        self.assertEqual(STORAGE_BYTES, 131072)
        self.assertEqual(cube.storage_bits, 1048576)
        self.assertEqual(cube.possible_states_exponent, 1048576)
        cube.set(0, 0, 0, 0xA)
        cube.set(0, 0, 1, 0x5)
        self.assertEqual(cube.get(0, 0, 0), 0xA)
        self.assertEqual(cube.get(0, 0, 1), 0x5)

    def test_all_48_orientations_are_bijections(self):
        coords = list(product(range(SIDE), repeat=3))
        self.assertEqual(len(coords), CELL_COUNT)
        orientations = list(cube_orientations())
        self.assertEqual(len(orientations), 48)
        for perm, flips in orientations:
            seen = bytearray(CELL_COUNT)
            inv_perm, inv_flips = inverse_orientation(perm, flips)
            for coord in coords:
                mapped = orient_coordinate(coord, perm, flips)
                idx = linear_index(*mapped)
                self.assertEqual(seen[idx], 0, (perm, flips, coord, mapped))
                seen[idx] = 1
                self.assertEqual(
                    orient_coordinate(mapped, inv_perm, inv_flips), coord
                )
            self.assertTrue(all(seen))

    def test_four_bit_planes_reconstruct_without_copy(self):
        cube = PackedFP4Cube.zeroed()
        samples = [(0, 0, 0), (1, 2, 3), (7, 8, 9), (63, 63, 63)]
        for n, coord in enumerate(samples):
            cube.set(*coord, (n * 5 + 11) & 0xF)
        for coord in samples:
            self.assertEqual(cube.reconstruct_from_planes(*coord), cube.get(*coord))

    def test_hierarchical_split_join_is_exact(self):
        for coord in product((0, 7, 8, 31, 32, 63), repeat=3):
            macro, local = split_hierarchical(coord)
            self.assertEqual(join_hierarchical(macro, local), coord)
        for coord in product(range(8), repeat=3):
            for local in ((0, 0, 0), (7, 7, 7), (3, 5, 6)):
                self.assertEqual(join_hierarchical(*split_hierarchical(
                    join_hierarchical(coord, local))), join_hierarchical(coord, local))

    def test_oriented_view_reads_same_underlying_cells(self):
        cube = PackedFP4Cube.zeroed()
        for i, coord in enumerate(((0, 1, 2), (63, 7, 31), (12, 44, 5))):
            cube.set(*coord, i + 9)
        for perm, flips in cube_orientations():
            for original in ((0, 1, 2), (63, 7, 31), (12, 44, 5)):
                # Query the coordinate in the transformed frame, then map back.
                inv = inverse_orientation(perm, flips)
                transformed = orient_coordinate(original, perm, flips)
                self.assertEqual(
                    cube.get(*original),
                    cube.get(*orient_coordinate(transformed, *inv))
                )

    def test_invalid_values_and_coordinates_rejected(self):
        cube = PackedFP4Cube.zeroed()
        with self.assertRaises(ValueError):
            cube.set(0, 0, 0, 16)
        with self.assertRaises(ValueError):
            cube.get(-1, 0, 0)
        with self.assertRaises(ValueError):
            cube.get_plane(4, 0, 0, 0)


if __name__ == "__main__":
    unittest.main()

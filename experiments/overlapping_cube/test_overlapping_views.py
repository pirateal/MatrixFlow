import unittest

from overlapping_cube import CELL_COUNT, PackedFP4Cube
from overlapping_views import combine_plane, pack_plane_pairs, plane_result_bit, projection_collision_count


class OverlappingViewOperationTests(unittest.TestCase):
    def make_cubes(self):
        a = PackedFP4Cube.zeroed()
        b = PackedFP4Cube.zeroed()
        for i in range(CELL_COUNT):
            a.set_index(i, (i * 7 + (i >> 5) + 3) & 15)
            b.set_index(i, (i * 11 + (i >> 3) + 9) & 15)
        return a, b

    def test_plane_view_is_compact_and_exact(self):
        a, _ = self.make_cubes()
        for plane in range(4):
            packed = pack_plane_pairs(a, plane)
            self.assertEqual(len(packed), CELL_COUNT // 4)
            for i in range(0, CELL_COUNT, 127):
                self.assertEqual(plane_result_bit(packed, i), (a.get_index(i) >> plane) & 1)

    def test_plane_boolean_operations_match_cellwise_reference(self):
        a, b = self.make_cubes()
        for plane in range(4):
            for operation in ("and", "xor", "or"):
                result = combine_plane(a, b, plane, operation)
                self.assertEqual(len(result), CELL_COUNT // 4)
                for i in range(0, CELL_COUNT, 113):
                    av = (a.get_index(i) >> plane) & 1
                    bv = (b.get_index(i) >> plane) & 1
                    expected = {"and": av & bv, "xor": av ^ bv, "or": av | bv}[operation]
                    self.assertEqual(plane_result_bit(result, i), expected)

    def test_plane_operation_does_not_mutate_source_storage(self):
        a, b = self.make_cubes()
        before_a, before_b = bytes(a.data), bytes(b.data)
        combine_plane(a, b, 2, "xor")
        self.assertEqual(bytes(a.data), before_a)
        self.assertEqual(bytes(b.data), before_b)

    def test_non_bijective_projection_collision_budget(self):
        projected, sources_per_coordinate, source_cells = projection_collision_count()
        self.assertEqual(projected, 4096)
        self.assertEqual(sources_per_coordinate, 64)
        self.assertEqual(projected * sources_per_coordinate, source_cells)
        # A projection that discards Z cannot recover which of 64 Z values was used.
        self.assertEqual(source_cells // projected, 64)


if __name__ == "__main__":
    unittest.main()

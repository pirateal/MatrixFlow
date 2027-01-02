import unittest

from ca3d import (
    initialize, run_partitioned, step_reference, split_blocks,
    step_partitioned, assemble_blocks,
)


class CellularAutomaton3DTests(unittest.TestCase):
    def test_initial_state_is_fp4(self):
        cells = initialize(12, 12, 12, seed=123)
        self.assertEqual(len(cells), 12 ** 3)
        self.assertTrue(all(value < 16 for value in cells))

    def test_zero_steps_preserves_state(self):
        initial = initialize(8, 8, 8, seed=7)
        self.assertEqual(run_partitioned(initial, (8, 8, 8), (2, 2, 2), 0), initial)

    def test_partitioned_matches_reference_for_multiple_grids(self):
        dims = (16, 16, 16)
        initial = initialize(*dims, seed=2027, density_pct=23)
        for grid in ((1, 1, 1), (2, 1, 1), (1, 2, 2), (2, 2, 2), (4, 2, 1)):
            with self.subTest(grid=grid):
                observed = run_partitioned(initial, dims, grid, 7)
                expected = initial
                for _ in range(7):
                    expected = step_reference(expected, *dims)
                self.assertEqual(observed, expected)

    def test_one_step_block_roundtrip(self):
        dims, grid = (8, 8, 8), (2, 2, 2)
        initial = initialize(*dims, seed=91)
        blocks = split_blocks(initial, dims, grid)
        self.assertEqual(assemble_blocks(blocks, dims, grid), initial)
        updated = step_partitioned(blocks, dims, grid)
        self.assertEqual(assemble_blocks(updated, dims, grid),
                         step_reference(initial, *dims))

    def test_invalid_partition_grid_rejected(self):
        initial = initialize(8, 8, 8)
        with self.assertRaises(ValueError):
            split_blocks(initial, (8, 8, 8), (3, 1, 1))


if __name__ == "__main__":
    unittest.main()

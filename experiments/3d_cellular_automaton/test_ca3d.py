import unittest
from pathlib import Path
import tempfile
import xml.etree.ElementTree as ET
import sys

from ca3d import (
    initialize, run_partitioned, step_reference, split_blocks,
    step_partitioned, assemble_blocks, pack_fp4 as runner_pack_fp4, unpack_fp4,
    build_worker_payload, worker_result_to_block, write_vti,
)


class CellularAutomaton3DTests(unittest.TestCase):
    def test_initial_state_is_fp4(self):
        cells = initialize(12, 12, 12, seed=123)
        self.assertEqual(len(cells), 12 ** 3)
        self.assertTrue(all(value < 16 for value in cells))

    def test_state_histogram_accounts_for_every_cell(self):
        dims = (8, 8, 8)
        initial = initialize(*dims, seed=55)
        final = run_partitioned(initial, dims, (2, 2, 2), 5)
        histogram = [final.count(value) for value in range(16)]
        self.assertEqual(sum(histogram), len(final))
        self.assertTrue(all(count >= 0 for count in histogram))

    def test_vti_export_contains_full_voxel_volume(self):
        dims = (4, 4, 4)
        cells = initialize(*dims, seed=19)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ca3d.vti"
            write_vti(str(path), cells, dims)
            root = ET.parse(path).getroot()
            piece = root.find(".//Piece")
            self.assertEqual(piece.attrib["Extent"], "0 4 0 4 0 4")
            data = root.find(".//DataArray")
            values = [int(value) for value in (data.text or "").split()]
            self.assertEqual(len(values), 64)
            self.assertEqual(values, list(cells))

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

    def test_fp4_pack_roundtrip_even_and_odd(self):
        for values in (bytearray([0, 1, 15, 8]), bytearray([15, 0, 7])):
            packed = runner_pack_fp4(values)
            self.assertEqual(unpack_fp4(packed, len(values)), values)
            self.assertEqual(len(packed), (len(values) + 1) // 2)

    def test_fp4_pack_rejects_invalid_state_and_padding(self):
        with self.assertRaises(ValueError):
            runner_pack_fp4(bytearray([16]))
        with self.assertRaises(ValueError):
            unpack_fp4(bytearray([0xF1]), 1)

    def test_hypercloud_worker_task_matches_local_partition(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hypercloud"))
        import runner_task
        dims, grid = (8, 8, 8), (2, 2, 2)
        initial = initialize(*dims, seed=2027)
        blocks = split_blocks(initial, dims, grid)
        local_next = step_partitioned(blocks, dims, grid)
        for coord in sorted(blocks):
            payload = build_worker_payload(blocks, dims, grid, coord)
            result = runner_task.execute("matrixflow.ca3d.partition_step", payload)
            self.assertEqual(result["execution_device"], "CPU")
            self.assertEqual(result["core_cells"], 64)
            observed = worker_result_to_block(coord, result, (4, 4, 4))
            self.assertEqual(len(observed.core), 64)
            self.assertEqual(observed.core, local_next[coord].core)

    def test_invalid_partition_grid_rejected(self):
        initial = initialize(8, 8, 8)
        with self.assertRaises(ValueError):
            split_blocks(initial, (8, 8, 8), (3, 1, 1))


if __name__ == "__main__":
    unittest.main()

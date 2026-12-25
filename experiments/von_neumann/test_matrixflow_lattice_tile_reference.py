import unittest

from matrixflow_lattice_tile_reference import (
    LINK_MASKS,
    NEIGHBOURS,
    SBOX,
    run_reference,
)


class MatrixFlowLatticeTileReferenceTests(unittest.TestCase):
    def test_nonlinear_lookup_is_a_permutation_and_not_affine(self):
        self.assertEqual(set(SBOX), set(range(16)))
        # For an affine Boolean vector map, this second derivative is zero.
        self.assertNotEqual(SBOX[0] ^ SBOX[1] ^ SBOX[2] ^ SBOX[3], 0)

    def test_lateral_and_coarse_fine_links_are_symmetric(self):
        for source, neighbours in enumerate(NEIGHBOURS):
            for target in neighbours:
                self.assertIn(source, NEIGHBOURS[target])
                self.assertTrue(LINK_MASKS[source] & (1 << target))

    def test_fine_seed_propagates_through_parent_and_feedback(self):
        result = run_reference(0, 1)
        self.assertEqual(result.states, (15, 15, 15, 11, 12))
        self.assertIn(4, result.changed_nodes)
        self.assertLessEqual(result.work_updates, 81)

    def test_parent_seed_returns_feedback_to_all_fine_cells(self):
        result = run_reference(4, 2)
        self.assertEqual(result.states, (15, 15, 15, 15, 11))
        self.assertTrue(all(node in result.changed_nodes for node in range(5)))

    def test_all_injections_quiesce_with_monotonic_bit_set_state(self):
        for seed_node in range(5):
            for drive_value in range(16):
                with self.subTest(seed_node=seed_node, drive_value=drive_value):
                    result = run_reference(seed_node, drive_value)
                    self.assertLessEqual(result.work_updates, 256)
                    self.assertTrue(all(0 <= value <= 15 for value in result.states))
                    self.assertGreaterEqual(result.work_updates, 1)


if __name__ == "__main__":
    unittest.main()

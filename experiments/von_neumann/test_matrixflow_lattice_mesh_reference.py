import unittest

from matrixflow_lattice_mesh_reference import mesh_neighbours, run_mesh_reference


class MatrixFlowLatticeMeshReferenceTests(unittest.TestCase):
    GEOMETRIES = ((2, 2), (3, 2), (1, 4), (4, 3))

    def test_rectangular_topology_has_symmetric_links(self):
        for grid_w, grid_h in self.GEOMETRIES:
            neighbours = mesh_neighbours(grid_w, grid_h)
            fine_count = grid_w * grid_h
            self.assertEqual(len(neighbours), fine_count + 1)
            self.assertEqual(neighbours[fine_count], tuple(range(fine_count)))
            for source, linked in enumerate(neighbours):
                for target in linked:
                    self.assertIn(source, neighbours[target])

    def test_parameterized_meshes_quiesce_for_every_single_event(self):
        for grid_w, grid_h in self.GEOMETRIES:
            node_count = grid_w * grid_h + 1
            for node in range(node_count):
                for value in range(16):
                    with self.subTest(grid=(grid_w, grid_h), node=node, value=value):
                        result = run_mesh_reference(grid_w, grid_h, node, value)
                        self.assertEqual(len(result.states), node_count)
                        self.assertTrue(all(0 <= state <= 15 for state in result.states))
                        self.assertLessEqual(result.work_updates, 4096)

    def test_bad_dimensions_and_node_values_are_rejected(self):
        with self.assertRaises(ValueError):
            mesh_neighbours(0, 2)
        with self.assertRaises(ValueError):
            run_mesh_reference(2, 2, 5, 16)
        with self.assertRaises(ValueError):
            run_mesh_reference(2, 2, 6, 1)


if __name__ == "__main__":
    unittest.main()

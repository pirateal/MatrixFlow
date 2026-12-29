import unittest

from matrixflow_lattice_reconstruction import (
    MatrixFlowLattice, OUTPUT_MASK, benchmark_summary, gf2_rank
)


class MatrixFlowLatticeTests(unittest.TestCase):
    def setUp(self):
        self.engine = MatrixFlowLattice()

    def test_all_256_requests_reconstruct_unique_outputs(self):
        outputs = self.engine.enumerate_all()
        self.assertEqual(len(outputs), 256)
        self.assertEqual(len({item.output for item in outputs}), 256)
        self.assertEqual({item.request for item in outputs}, set(range(256)))

    def test_each_path_consumes_eight_binary_decisions(self):
        for request in range(256):
            result = self.engine.reconstruct(request)
            self.assertEqual(len(result.path), 8)
            self.assertEqual(result.path, tuple((request >> i) & 1 for i in range(8)))

    def test_matrix_is_exact_8_by_8_representation(self):
        for request in range(256):
            result = self.engine.reconstruct(request)
            self.assertEqual(len(result.matrix), 8)
            self.assertTrue(all(len(row) == 8 for row in result.matrix))
            flattened = sum(
                result.matrix[row][col] << (row * 8 + col)
                for row in range(8) for col in range(8)
            )
            self.assertEqual(flattened, result.output)
            self.assertLessEqual(result.output, OUTPUT_MASK)

    def test_basis_is_independent_and_compact(self):
        self.assertEqual(gf2_rank(self.engine.basis), 8)
        self.assertEqual(self.engine.stored_basis_bytes, 64)

    def test_invalid_requests_rejected(self):
        for invalid in (-1, 256, 1.5, True):
            with self.assertRaises(ValueError):
                self.engine.reconstruct(invalid)

    def test_non_independent_basis_rejected(self):
        with self.assertRaises(ValueError):
            MatrixFlowLattice((0,) * 8)

    def test_report(self):
        report = benchmark_summary()
        self.assertEqual(report["requests"], 256)
        self.assertEqual(report["unique_outputs"], 256)
        self.assertEqual(report["basis_storage_reduction"], 32)


if __name__ == "__main__":
    unittest.main()

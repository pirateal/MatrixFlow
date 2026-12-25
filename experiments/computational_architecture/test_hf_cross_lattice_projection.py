import unittest
import numpy as np

from hf_cross_lattice_projection import run_case, shared_local_bases, reconstruct


class CrossLatticeProjectionTests(unittest.TestCase):
    def make_exact_weight(self):
        rng = np.random.default_rng(17)
        block_size, out_blocks, in_blocks, rank = 8, 3, 2, 3
        u0, _ = np.linalg.qr(rng.standard_normal((block_size, rank)))
        v0, _ = np.linalg.qr(rng.standard_normal((block_size, rank)))
        cores = rng.standard_normal((out_blocks, in_blocks, rank, rank)).astype(np.float32)
        blocks = np.einsum("pi,abij,qj->abpq", u0, cores, v0, optimize=True)
        return blocks.transpose(0, 2, 1, 3).reshape(out_blocks * block_size, in_blocks * block_size)

    def test_exact_shared_basis_tensor_reconstructs(self):
        weight = self.make_exact_weight()
        u, v, cores, _ = shared_local_bases(weight, block_size=8, rank=3)
        rebuilt = reconstruct(u, v, cores)
        relative_error = np.linalg.norm(rebuilt - weight) / np.linalg.norm(weight)
        self.assertLess(relative_error, 1e-5)

    def test_run_case_records_accuracy_storage_and_speed(self):
        weight = self.make_exact_weight()
        record = run_case(
            weight, "test/model", "a" * 40, "b" * 64, 0, "gate_proj",
            block_size=8, rank=3, residual_density=0.0, repeats=2, batch_size=4,
        )
        self.assertLess(record.output_relative_error, 1e-3)
        self.assertEqual(record.factor_dtype, "float16")
        self.assertFalse(record.factor_creation_in_apply)
        self.assertTrue(record.residual_coordinates_included)
        self.assertGreater(record.storage_ratio, 1.0)

    def test_residual_coordinate_cost_is_included(self):
        weight = np.random.default_rng(3).standard_normal((24, 16)).astype(np.float32)
        record = run_case(
            weight, "test/model", "a" * 40, "b" * 64, 0, "up_proj",
            block_size=8, rank=2, residual_density=0.05, repeats=1, batch_size=2,
        )
        expected_index = record.residual_nonzeros * (
            max(1, (24 - 1).bit_length()) + max(1, (16 - 1).bit_length())
        )
        self.assertEqual(record.residual_index_bits, expected_index)
        self.assertGreaterEqual(
            record.residual_storage_bits,
            expected_index + 4 * record.residual_nonzeros,
        )

    def test_pass45_refinement_experiment_name_is_recorded(self):
        weight = self.make_exact_weight()
        record = run_case(
            weight, "test/model", "a" * 40, "b" * 64, 0, "gate_proj",
            block_size=8, rank=3, residual_density=0.05, repeats=1, batch_size=2,
            experiment_name="pass45_hf_cross_lattice_rank_residual_refinement",
        )
        self.assertEqual(record.experiment, "pass45_hf_cross_lattice_rank_residual_refinement")
        self.assertEqual(record.factor_dtype, "float16")

    def test_nondivisible_dimensions_rejected(self):
        weight = np.zeros((17, 16), dtype=np.float32)
        with self.assertRaises(ValueError):
            shared_local_bases(weight, block_size=8, rank=2)


if __name__ == "__main__":
    unittest.main(verbosity=2)

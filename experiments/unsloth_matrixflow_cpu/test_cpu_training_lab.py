import unittest

import numpy as np

from cpu_training_lab import lattice16_decode, lattice16_encode, train


class CpuTrainingLabTests(unittest.TestCase):
    def test_lattice_codes_are_four_bit_values(self):
        values = np.array([-2.0, -1.0, 0.0, 1.0, 2.0], dtype=np.float32)
        codes, lo, scale = lattice16_encode(values)
        self.assertTrue(np.all(codes <= 15))
        restored = lattice16_decode(codes, lo, scale)
        self.assertLess(float(np.max(np.abs(values - restored))), 0.15)

    def test_training_is_finite_and_reproducible(self):
        config = {"hidden": 8, "learning_rate": 0.05, "epochs": 8}
        first = train(config, seed=123)
        second = train(config, seed=123)
        self.assertEqual(first["test_mse_fp32"], second["test_mse_fp32"])
        self.assertTrue(np.isfinite(first["test_mse_lattice16"]))
        self.assertEqual(first["validation"], "pass")


if __name__ == "__main__":
    unittest.main()

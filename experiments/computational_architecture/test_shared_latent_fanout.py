import unittest

import numpy as np

from shared_latent_fanout import dense_bank, run_experiment, shared_bank


class SharedLatentFanoutTests(unittest.TestCase):
    def test_exact_equivalence_multiple_shapes(self):
        for heads, batch, outputs, inputs, rank in (
            (1, 1, 8, 12, 3),
            (3, 5, 16, 24, 4),
            (6, 2, 31, 19, 7),
        ):
            rng = np.random.default_rng(heads + batch)
            a = rng.standard_normal((heads, outputs, rank), dtype=np.float32)
            b = rng.standard_normal((rank, inputs), dtype=np.float32)
            x = rng.standard_normal((batch, inputs), dtype=np.float32)
            np.testing.assert_allclose(
                shared_bank(a, b, x), dense_bank(a, b, x),
                rtol=2e-5, atol=2e-4,
            )

    def test_reported_operation_and_storage_counts(self):
        r = run_experiment(heads=3, batch=2, outputs=10, inputs=12,
                           rank=4, repeats=2)
        self.assertEqual(r.dense_weight_elements, 3 * 10 * 12)
        self.assertEqual(r.factor_elements, 4 * 12 + 3 * 10 * 4)
        self.assertEqual(r.dense_macs, 3 * 2 * 10 * 12)
        self.assertEqual(r.shared_macs, 2 * 4 * 12 + 3 * 2 * 10 * 4)
        self.assertLess(r.max_abs_error, 2e-4)

    def test_invalid_rank_rejected(self):
        with self.assertRaises(ValueError):
            run_experiment(outputs=8, inputs=12, rank=9, repeats=1)


if __name__ == "__main__":
    unittest.main()

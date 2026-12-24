import unittest

import numpy as np

from matrixflow_adaptive_region import RegionDescriptor, evaluate_region


class AdaptiveRegionTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(20261224)

    def test_structured_region_selects_compressed_candidate_when_valid(self):
        # Construct a rank-4 matrix with small noise; rank-4 SVD should recover
        # its output on held-out probes to numerical precision.
        left = self.rng.normal(size=(48, 4)).astype(np.float32)
        right = self.rng.normal(size=(4, 64)).astype(np.float32)
        w = left @ right
        x = self.rng.normal(size=(12, 64)).astype(np.float32)
        d = RegionDescriptor("structured_gate", w.shape, error_budget=1e-5,
                             memory_budget_bytes=3000)
        report = evaluate_region(d, w, x, svd_ranks=(2, 4, 8), warmup=0, repeats=2)
        self.assertEqual(report["selection_status"], "selected")
        self.assertTrue(any(c["name"] == "svd_rank_4" and c["meets_error_budget"]
                            for c in report["candidates"]))
        self.assertLess(report["selected"]["storage_bytes"], report["baseline"]["storage_bytes"])

    def test_unstructured_region_keeps_safe_dense_fallback_under_tight_error(self):
        w = self.rng.normal(size=(32, 48)).astype(np.float32)
        x = self.rng.normal(size=(5, 48)).astype(np.float32)
        d = RegionDescriptor("unstructured", w.shape, error_budget=0.0)
        report = evaluate_region(d, w, x, svd_ranks=(2, 4), warmup=0, repeats=1)
        self.assertEqual(report["selection_status"], "selected")
        self.assertEqual(report["selected"]["name"], "dense_fp32")
        self.assertAlmostEqual(report["selected"]["output_relative_l2"], 0.0, places=12)

    def test_memory_budget_is_enforced(self):
        w = self.rng.normal(size=(16, 24)).astype(np.float32)
        x = self.rng.normal(size=(3, 24)).astype(np.float32)
        d = RegionDescriptor("memory_limited", w.shape, error_budget=1.0,
                             memory_budget_bytes=1)
        report = evaluate_region(d, w, x, svd_ranks=(2,), warmup=0, repeats=1)
        self.assertEqual(report["selection_status"], "no_candidate_meets_contract")
        self.assertIsNone(report["selected"])

    def test_packed_int4_handles_odd_matrix_element_count(self):
        w = self.rng.normal(size=(7, 5)).astype(np.float32)
        x = self.rng.normal(size=(3, 5)).astype(np.float32)
        report = evaluate_region(
            RegionDescriptor("odd_int4", w.shape, error_budget=10.0),
            w, x, svd_ranks=(2,), warmup=0, repeats=1)
        int4 = next(c for c in report["candidates"] if c["name"] == "int4_rowwise")
        self.assertEqual(int4["storage_bytes"], (w.size + 1) // 2 + 7 * 4)
        self.assertEqual(int4["details"]["decode_temporary_bytes"], w.size * 4)

    def test_descriptor_rejects_invalid_shape(self):
        with self.assertRaises(ValueError):
            RegionDescriptor("bad", (0, 4)).validate()

    def test_activation_shape_is_checked(self):
        w = np.ones((4, 5), dtype=np.float32)
        x = np.ones((2, 6), dtype=np.float32)
        with self.assertRaises(ValueError):
            evaluate_region(RegionDescriptor("bad_x", w.shape), w, x, repeats=1)


if __name__ == "__main__":
    unittest.main()

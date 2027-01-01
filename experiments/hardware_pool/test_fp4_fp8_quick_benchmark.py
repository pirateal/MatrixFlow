#!/usr/bin/env python3
"""Regression test for the quick FP4/FP8 Hypercloud comparison."""
from __future__ import annotations

import unittest

from fp4_fp8_quick_benchmark import run_quick_benchmark


class FP4FP8QuickBenchmarkTests(unittest.TestCase):
    def test_same_inputs_verify_and_report_two_to_one_storage(self) -> None:
        report = run_quick_benchmark(length=32768, seed=19)
        self.assertTrue(report["comparison"]["all_results_verified"])
        self.assertEqual(report["results"]["fp4"]["cells"], 32768)
        self.assertEqual(report["results"]["fp8"]["cells"], 32768)
        self.assertEqual(
            report["results"]["fp8"]["output_bytes"],
            2 * report["results"]["fp4"]["output_bytes"],
        )
        self.assertEqual(
            report["results"]["fp4"]["wrap_or_carry_count"],
            report["results"]["fp8"]["wrap_or_carry_count"],
        )
        self.assertEqual(
            report["results"]["fp8"]["output_sum"]
            - report["results"]["fp4"]["output_sum"],
            16 * report["comparison"]["fp4_wrapped_additions"],
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)

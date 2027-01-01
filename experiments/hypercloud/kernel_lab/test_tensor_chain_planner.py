#!/usr/bin/env python3
import itertools
import unittest

from tensor_chain_planner import optimal_plan


def brute(dims):
    n = len(dims) - 1
    def solve(i, j):
        if i == j:
            return 0
        return min(
            solve(i, k) + solve(k + 1, j) + dims[i] * dims[k + 1] * dims[j + 1]
            for k in range(i, j)
        )
    return solve(0, n - 1)


class TensorChainPlannerTests(unittest.TestCase):
    def test_classic_matrix_chain_reference(self):
        result = optimal_plan([30, 35, 15, 5, 10, 20, 25])
        self.assertEqual(result["minimum_multiply_accumulate_cost"], 15125)
        self.assertEqual(result["minimum_flops_estimate"], 30250)
        self.assertEqual(result["matrix_count"], 6)

    def test_matches_three_tensor_lab_right_association(self):
        result = optimal_plan([64, 16, 64, 16])
        self.assertEqual(result["minimum_multiply_accumulate_cost"], 32768)
        self.assertEqual(result["parenthesization"], "(T0*(T1*T2))")

    def test_dynamic_program_matches_exhaustive_small_chains(self):
        for dims in ([2, 3, 4, 5], [5, 2, 7, 3, 4], [3, 6, 2, 8, 4]):
            self.assertEqual(
                optimal_plan(dims)["minimum_multiply_accumulate_cost"],
                brute(dims),
            )

    def test_rejects_invalid_dimensions(self):
        for dims in ([2, 3], [2, 0, 4], [-1, 3, 4], [1] * 66):
            with self.assertRaises(ValueError):
                optimal_plan(dims)


if __name__ == "__main__":
    unittest.main()

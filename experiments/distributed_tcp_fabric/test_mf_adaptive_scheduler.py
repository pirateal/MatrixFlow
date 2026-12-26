import unittest

from mf_framed_coordinator import (
    ADAPTIVE_MAX_TILE,
    ADAPTIVE_MIN_TILE,
    adaptive_input_values,
    adaptive_tile_size,
    adaptive_transform,
    adaptive_work_budgets,
)


class MatrixFlowAdaptiveSchedulerTests(unittest.TestCase):
    def test_tile_size_is_clamped_at_minimum(self):
        self.assertEqual(adaptive_tile_size(0.0), ADAPTIVE_MIN_TILE)
        self.assertEqual(adaptive_tile_size(1.0), ADAPTIVE_MIN_TILE)

    def test_tile_size_is_clamped_at_maximum(self):
        self.assertEqual(adaptive_tile_size(1_000_000_000.0), ADAPTIVE_MAX_TILE)

    def test_faster_worker_gets_larger_or_equal_tile(self):
        slow_tile = adaptive_tile_size(2_000_000.0)
        fast_tile = adaptive_tile_size(8_000_000.0)
        self.assertGreaterEqual(fast_tile, slow_tile)

    def test_measured_runner_rate_difference_changes_tile_size(self):
        coordinator_rate = adaptive_tile_size(17_000_000.0)
        remote_rate = adaptive_tile_size(23_500_000.0)
        self.assertGreater(remote_rate, coordinator_rate)

    def test_adaptive_budgets_conserve_the_full_workload(self):
        rates = {1: 17_000_000.0, 2: 23_000_000.0, 3: 28_000_000.0}
        budgets = adaptive_work_budgets(rates)
        self.assertEqual(sum(budgets.values()), 196608)
        self.assertTrue(all(value % 4096 == 0 for value in budgets.values()))

    def test_faster_peer_receives_larger_work_budget(self):
        rates = {1: 17_000_000.0, 2: 23_000_000.0, 3: 28_000_000.0}
        budgets = adaptive_work_budgets(rates)
        self.assertGreater(budgets[3], budgets[2])
        self.assertGreater(budgets[2], budgets[1])

    def test_tile_size_is_multiple_of_tile_unit(self):
        for rate in (100_000.0, 1_000_000.0, 3_500_000.0, 9_000_000.0, 50_000_000.0):
            self.assertEqual(adaptive_tile_size(rate) % 4096, 0)

    def test_adaptive_input_is_deterministic_fp4(self):
        values = adaptive_input_values(13001, 64)
        self.assertEqual(values, adaptive_input_values(13001, 64))
        self.assertEqual(len(values), 64)
        self.assertTrue(all(0 <= value <= 15 for value in values))

    def test_adaptive_transform_is_deterministic_fp4(self):
        values = adaptive_input_values(13005, 128)
        output = adaptive_transform(values, worker_id=2, task_id=13005)
        self.assertEqual(output, adaptive_transform(values, 2, 13005))
        self.assertEqual(len(output), len(values))
        self.assertTrue(all(0 <= value <= 15 for value in output))


if __name__ == "__main__":
    unittest.main(verbosity=2)

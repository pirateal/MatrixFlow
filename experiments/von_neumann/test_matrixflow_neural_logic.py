"""Tests for the recurrent FP4 neural-logic lattice."""
from __future__ import annotations

import unittest

from matrixflow_neural_logic import (
    CELL_COUNT,
    NeuralLogicLattice,
    ZERO,
    run_demo,
)


class NeuralLogicLatticeTests(unittest.TestCase):
    def test_rejects_bad_shapes_and_codes(self):
        with self.assertRaises(ValueError):
            NeuralLogicLattice([ZERO] * 15)
        with self.assertRaises(ValueError):
            NeuralLogicLattice([ZERO] * 15 + [16])

    def test_one_step_uses_double_buffered_snapshot(self):
        initial = [ZERO] * CELL_COUNT
        initial[5] = 0x4
        initial[10] = 0x2
        lattice = NeuralLogicLattice(initial)
        result = lattice.step()
        self.assertEqual(len(result.state), CELL_COUNT)
        self.assertEqual(result.metrics.dot_products, CELL_COUNT)
        self.assertEqual(result.metrics.lane_multiply_slots, CELL_COUNT * 16)
        self.assertEqual(result.metrics.active_lane_products, CELL_COUNT * 5)
        self.assertEqual(result.metrics.local_state_reads, CELL_COUNT * 5)
        self.assertEqual(result.metrics.external_state_reads, 0)
        self.assertEqual(result.metrics.external_state_writes, 0)
        self.assertEqual(tuple(lattice.state), result.state)

    def test_recurrent_feedback_is_deterministic_and_changes_seed(self):
        first, _ = run_demo(steps=8)
        second, _ = run_demo(steps=8)
        self.assertEqual(first.state, second.state)
        self.assertNotEqual(first.state, [ZERO] * CELL_COUNT)
        self.assertTrue(all(0 <= code < 16 for code in first.state))

    def test_each_step_reads_only_previous_local_state(self):
        lattice, results = run_demo(steps=12)
        self.assertEqual(len(results), 12)
        self.assertTrue(all(r.metrics.external_state_reads == 0 for r in results))
        self.assertTrue(all(r.metrics.external_state_writes == 0 for r in results))
        self.assertEqual(len(lattice.state), CELL_COUNT)

    def test_step_count_validation(self):
        lattice = NeuralLogicLattice([ZERO] * CELL_COUNT)
        for steps in (0, -1, 257, 1.5):
            with self.subTest(steps=steps), self.assertRaises(ValueError):
                lattice.run(steps)


if __name__ == "__main__":
    unittest.main()

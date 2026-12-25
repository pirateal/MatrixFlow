"""Tests for the two-layer recurrent FP4 neural lattice."""
import unittest

from matrixflow_two_layer_neural_lattice import (
    CELLS,
    ZERO,
    TwoLayerNeuralLattice,
    seed_demo,
)


class TwoLayerLatticeTests(unittest.TestCase):
    def test_rejects_invalid_layer_shapes_and_codes(self):
        with self.assertRaises(ValueError):
            TwoLayerNeuralLattice([ZERO] * 15, [ZERO] * CELLS)
        with self.assertRaises(ValueError):
            TwoLayerNeuralLattice([ZERO] * 15 + [16], [ZERO] * CELLS)

    def test_each_layer_executes_sixteen_dot_products(self):
        machine = seed_demo()
        result = machine.step()
        self.assertEqual(result.metrics.layer_a.dot_products, CELLS)
        self.assertEqual(result.metrics.layer_b.dot_products, CELLS)
        self.assertEqual(result.metrics.layer_a.lane_slots, CELLS * 16)
        self.assertEqual(result.metrics.layer_a.active_products, CELLS * 10)
        self.assertEqual(result.metrics.layer_a.local_reads, CELLS * 5)
        self.assertEqual(result.metrics.layer_a.cross_layer_reads, CELLS * 5)
        self.assertEqual(result.metrics.state_bank_commits, 2)
        self.assertEqual(result.metrics.external_intermediate_reads, 0)

    def test_both_layers_change_and_feedback_is_deterministic(self):
        first = seed_demo()
        second = seed_demo()
        initial_a, initial_b = tuple(first.layer_a), tuple(first.layer_b)
        first.run(8)
        second.run(8)
        self.assertNotEqual(tuple(first.layer_a), initial_a)
        self.assertNotEqual(tuple(first.layer_b), initial_b)
        self.assertEqual(first.layer_a, second.layer_a)
        self.assertEqual(first.layer_b, second.layer_b)
        self.assertTrue(all(0 <= v < 16 for v in first.layer_a + first.layer_b))

    def test_snapshot_commit_and_external_traffic_accounting(self):
        machine = seed_demo()
        result = machine.step()
        self.assertEqual(tuple(machine.layer_a), result.layer_a)
        self.assertEqual(tuple(machine.layer_b), result.layer_b)
        self.assertEqual(result.metrics.external_intermediate_reads, 0)
        # Cross-layer feedback is counted separately from same-layer reads.
        self.assertEqual(result.metrics.layer_a.cross_layer_reads, CELLS * 5)
        self.assertEqual(result.metrics.layer_b.cross_layer_reads, CELLS * 5)

    def test_step_count_validation(self):
        machine = seed_demo()
        for invalid in (0, -1, 257, 1.25):
            with self.subTest(steps=invalid), self.assertRaises(ValueError):
                machine.run(invalid)


if __name__ == "__main__":
    unittest.main()

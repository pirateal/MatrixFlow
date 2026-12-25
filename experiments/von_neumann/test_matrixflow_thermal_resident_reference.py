"""Tests for the resident thermal double-buffer reference contract."""
import unittest

from matrixflow_thermal_diffusion import build_step_cases, initial_temperature
from matrixflow_thermal_resident_reference import ResidentThermalReference


class ResidentThermalReferenceTests(unittest.TestCase):
    def test_six_steps_match_existing_fp4_oracle(self):
        initial = initial_temperature()
        expected = list(initial)
        for _ in range(6):
            _, expected = build_step_cases(expected)

        engine = ResidentThermalReference(initial)
        engine.start(6)
        actual = engine.run()
        self.assertEqual(actual, expected)
        self.assertTrue(engine.done)
        self.assertFalse(engine.busy)
        self.assertEqual(engine.read_final_state(), expected)
        metrics = engine.metrics()
        self.assertEqual(metrics.initial_state_loads, 1)
        self.assertEqual(metrics.inter_step_external_reads, 0)
        self.assertEqual(metrics.final_state_readbacks, 1)
        self.assertEqual(metrics.internal_cell_updates, 72)

    def test_non_symmetric_state_exercises_all_cells_and_boundaries(self):
        initial = [float(i * i % 11) for i in range(12)]
        expected = list(initial)
        for _ in range(3):
            _, expected = build_step_cases(expected)
        engine = ResidentThermalReference(initial)
        engine.start(3)
        self.assertEqual(engine.run(), expected)
        self.assertEqual(engine.metrics().internal_cell_updates, 36)

    def test_rejects_busy_restart_and_invalid_counts(self):
        engine = ResidentThermalReference(initial_temperature())
        for count in (0, 33, -1):
            with self.assertRaises(ValueError):
                engine.start(count)
        engine.start(2)
        with self.assertRaises(RuntimeError):
            engine.start(1)
        with self.assertRaises(RuntimeError):
            engine.read_final_state()

    def test_final_state_unavailable_before_completion(self):
        engine = ResidentThermalReference(initial_temperature())
        with self.assertRaises(RuntimeError):
            engine.read_final_state()


if __name__ == "__main__":
    unittest.main()

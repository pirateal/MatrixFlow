"""Unit tests for MatrixFlow's FP4 thermal-diffusion mapping."""
import unittest
from matrixflow_thermal_diffusion import (
    GRID_W, PE_COUNT, build_step_cases, encode_fp4, fp32_step, initial_temperature,
)


class ThermalDiffusionTests(unittest.TestCase):
    def test_fp4_values_and_saturation(self):
        expected = {0.0: 0x0, 0.5: 0x1, 1.0: 0x2, 1.5: 0x3,
                    2.0: 0x4, 3.0: 0x5, 4.0: 0x6, 6.0: 0x7,
                    8.0: 0x7, -1.0: 0xA}
        for value, code in expected.items():
            self.assertEqual(encode_fp4(value), code)

    def test_first_hotspot_step_matches_fp32_exactly(self):
        initial = initial_temperature(hot_value=12.0)
        cases, fp4_next = build_step_cases(initial)
        fp32_next = fp32_step(initial)
        self.assertEqual(len(cases), PE_COUNT)
        self.assertEqual(fp4_next, fp32_next)
        self.assertEqual(fp4_next[1 * GRID_W + 1], 6.0)
        self.assertEqual(fp4_next[1], 1.5)
        self.assertEqual(fp4_next[4], 1.5)
        self.assertEqual(fp4_next[6], 1.5)
        self.assertEqual(fp4_next[9], 1.5)

    def test_each_pe_uses_five_stencil_terms(self):
        cases, _ = build_step_cases(initial_temperature())
        self.assertEqual(len(cases), 12)
        for case in cases:
            self.assertEqual(len(case.activations), 16)
            self.assertEqual(case.weights[:5], (0x2, 0x1, 0x1, 0x1, 0x1))
            self.assertEqual(case.weights[5:], (0,) * 11)

    def test_fp32_zero_flux_update_preserves_total_heat(self):
        state = initial_temperature(hot_value=12.0)
        after = fp32_step(state)
        self.assertAlmostEqual(sum(state), sum(after), places=5)
        self.assertTrue(all(0.0 <= value <= 12.0 for value in after))

    def test_quantized_model_stays_finite_for_eight_steps(self):
        state = initial_temperature(hot_value=12.0)
        for _ in range(8):
            _, state = build_step_cases(state)
            self.assertTrue(all(0.0 <= value <= 12.0 for value in state))


if __name__ == "__main__":
    unittest.main()

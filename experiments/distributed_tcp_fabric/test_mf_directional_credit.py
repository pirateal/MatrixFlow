import unittest

from mf_directional_credit import AdaptiveCreditController


class AdaptiveCreditControllerTests(unittest.TestCase):
    def test_stable_low_latency_additively_increases_window(self):
        controller = AdaptiveCreditController(
            min_window=8, max_window=20, window=16, increase_every=4
        )
        for _ in range(8):
            controller.observe(0.010, 1)
        self.assertEqual(controller.window, 18)
        self.assertEqual(
            controller.adjustments,
            [(16, 17, "stable_additive_increase"),
             (17, 18, "stable_additive_increase")],
        )

    def test_repeated_worker_slab_pressure_multiplicatively_decreases(self):
        controller = AdaptiveCreditController(
            min_window=8, max_window=128, window=40, congestion_samples=3
        )
        for _ in range(3):
            controller.observe(0.010, 38)
        self.assertEqual(controller.window, 28)
        self.assertEqual(
            controller.adjustments[-1],
            (40, 28, "worker_slab_pressure"),
        )

    def test_high_rtt_causes_conservative_decrease(self):
        controller = AdaptiveCreditController(
            min_window=8, max_window=128, window=40,
            congestion_samples=3, ewma_weight=1.0,
        )
        controller.observe(0.010, 1)
        for _ in range(3):
            controller.observe(0.030, 1)
        self.assertEqual(controller.window, 28)
        self.assertEqual(controller.adjustments[-1][2], "round_trip_latency")

    def test_window_is_clamped_at_minimum_and_maximum(self):
        low = AdaptiveCreditController(min_window=8, max_window=8, window=8)
        for _ in range(20):
            low.observe(0.010, 8)
        self.assertEqual(low.window, 8)

        high = AdaptiveCreditController(
            min_window=8, max_window=9, window=9, increase_every=1
        )
        for _ in range(10):
            high.observe(0.010, 0)
        self.assertEqual(high.window, 9)

    def test_rejects_invalid_samples(self):
        controller = AdaptiveCreditController()
        with self.assertRaises(ValueError):
            controller.observe(0.0, 0)
        with self.assertRaises(ValueError):
            controller.observe(0.01, -1)


if __name__ == "__main__":
    unittest.main(verbosity=2)

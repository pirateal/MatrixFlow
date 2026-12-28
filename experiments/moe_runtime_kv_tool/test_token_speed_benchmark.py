import unittest

from token_speed_benchmark import summarize_run


class TokenSpeedMetricsTests(unittest.TestCase):
    def test_prefill_decode_and_total_rates(self):
        report = summarize_run(
            prompt_tokens=40,
            generated_tokens=10,
            decode_steps=9,
            prefill_seconds=2.0,
            decode_seconds=3.0,
        )
        self.assertEqual(report["time_to_first_token_ms"], 2000.0)
        self.assertEqual(report["prefill_tokens_per_second"], 20.0)
        self.assertEqual(report["decode_tokens_per_second"], 3.0)
        self.assertEqual(report["decode_ms_per_token"], 1000.0 / 3.0)
        self.assertEqual(report["end_to_end_generated_tokens_per_second"], 2.0)

    def test_single_generated_token_has_no_decode_rate(self):
        report = summarize_run(
            prompt_tokens=8,
            generated_tokens=1,
            decode_steps=0,
            prefill_seconds=0.5,
            decode_seconds=0.0,
        )
        self.assertEqual(report["decode_tokens_per_second"], 0.0)
        self.assertEqual(report["end_to_end_generated_tokens_per_second"], 2.0)

    def test_rejects_invalid_timing(self):
        with self.assertRaises(ValueError):
            summarize_run(8, 2, 1, 0.0, 1.0)
        with self.assertRaises(ValueError):
            summarize_run(8, 2, 1, 1.0, -1.0)


if __name__ == "__main__":
    unittest.main()

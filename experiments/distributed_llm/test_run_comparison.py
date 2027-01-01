import unittest

from run_comparison import parse_rate


class ParseLlamaRateTests(unittest.TestCase):
    def test_current_interactive_generation_summary(self):
        output = "[ Prompt: 119.8 t/s | Generation: 24.8 t/s ]"
        self.assertEqual(parse_rate(output, "eval time"), 24.8)

    def test_current_interactive_prompt_summary(self):
        output = "[ Prompt: 119.8 t/s | Generation: 24.8 t/s ]"
        self.assertEqual(parse_rate(output, "prompt eval time"), 119.8)

    def test_legacy_eval_time_summary(self):
        output = "eval time = 1935.42 ms / 48 runs (24.80 tokens per second)"
        self.assertEqual(parse_rate(output, "eval time"), 24.8)

    def test_legacy_prompt_eval_summary(self):
        output = "prompt eval time = 83.47 ms / 10 tokens (119.80 tokens per second)"
        self.assertEqual(parse_rate(output, "prompt eval time"), 119.8)

    def test_missing_rate_is_none(self):
        self.assertIsNone(parse_rate("model loaded successfully", "eval time"))


if __name__ == "__main__":
    unittest.main()

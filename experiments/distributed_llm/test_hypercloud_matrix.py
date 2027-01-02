import unittest
from run_hypercloud_matrix import rate

class TokenRateParserTests(unittest.TestCase):
    def test_decode_rate_does_not_match_prompt_rate(self):
        sample = (
            "prompt eval time = 20.00 ms / 10 tokens (500.00 tokens per second)\n"
            "eval time = 40.00 ms / 10 runs (250.00 tokens per second)\n"
        )
        self.assertEqual(rate(sample, "eval time"), 250.0)
        self.assertEqual(rate(sample, "prompt eval time"), 500.0)

    def test_missing_rate_is_none(self):
        self.assertIsNone(rate("no timing summary here", "eval time"))

if __name__ == "__main__":
    unittest.main()

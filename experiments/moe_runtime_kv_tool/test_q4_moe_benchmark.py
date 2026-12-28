import unittest
from q4_moe_benchmark import PROMPT, MODELS

class Q4MoeBenchmarkConfigTests(unittest.TestCase):
    def test_dense_and_moe_are_q4km_targets(self):
        self.assertEqual(len(MODELS), 2)
        self.assertEqual(MODELS[0]["architecture"], "dense")
        self.assertEqual(MODELS[1]["architecture"], "mixture_of_experts")
        self.assertEqual(MODELS[1]["active_parameters"], "2.7B")
        self.assertIn("CPU cache locality", PROMPT)

if __name__ == "__main__":
    unittest.main()

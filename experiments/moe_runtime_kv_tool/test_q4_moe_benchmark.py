import unittest
from q4_moe_benchmark import PROMPT, MODELS


class Q4MoeBenchmarkConfigTests(unittest.TestCase):
    def test_six_q4km_targets_cover_dense_and_moe(self):
        self.assertEqual(len(MODELS), 6)
        self.assertEqual(len({model["key"] for model in MODELS}), 6)
        self.assertEqual(
            {model["key"] for model in MODELS},
            {
                "qwen3_06b_q4km",
                "qwen3_17b_q4km",
                "llama32_1b_q4km",
                "gemma3_1b_q4km",
                "phi4_mini_q4km",
                "qwen15_moe_a27b_q4km",
            },
        )
        moe = next(model for model in MODELS if model["architecture"] == "mixture_of_experts")
        self.assertEqual(moe["active_parameters"], "2.7B")
        self.assertEqual(moe["total_parameters"], "14.3B")
        for model in MODELS:
            self.assertTrue(model["filename"].lower().endswith("q4_k_m.gguf"))
            self.assertTrue(model["repo_id"])
            self.assertIn("\\n", model["chat_suffix"] if "\\n" in model["chat_suffix"] else "\\n")

    def test_prompt_is_common(self):
        self.assertIn("CPU cache locality", PROMPT)


if __name__ == "__main__":
    unittest.main()

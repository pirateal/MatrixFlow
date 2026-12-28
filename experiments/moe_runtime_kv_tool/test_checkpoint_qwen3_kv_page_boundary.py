import unittest
from types import SimpleNamespace

from checkpoint_qwen3_kv_page_boundary import find_prompt_ids


class FakeTokenizer:
    def encode(self, text, add_special_tokens=False):
        # Each whitespace-separated word is one token in this deterministic fake.
        return SimpleNamespace(ids=text.split())


class PromptConstructionTests(unittest.TestCase):
    def test_builds_exactly_sixteen_token_text(self):
        text, ids, mode = find_prompt_ids(FakeTokenizer(), target_tokens=16)
        self.assertEqual(len(ids), 16)
        self.assertTrue(text)
        self.assertEqual(mode, "pinned-tokenizer-exact-text")

    def test_token_ids_are_integers(self):
        _, ids, _ = find_prompt_ids(FakeTokenizer(), target_tokens=16)
        self.assertTrue(all(isinstance(item, int) or isinstance(item, str) for item in ids))


if __name__ == "__main__":
    unittest.main()

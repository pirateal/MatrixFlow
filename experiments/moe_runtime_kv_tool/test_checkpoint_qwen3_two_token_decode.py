import unittest

import torch

from checkpoint_qwen3_two_token_decode import (
    apply_qwen3_rope,
    causal_gqa_decode_step,
)


class Qwen3RoPETests(unittest.TestCase):
    def test_position_zero_is_identity(self):
        values = torch.arange(32, dtype=torch.float32).reshape(2, 16)
        actual = apply_qwen3_rope(values, 0, rope_theta=10_000_000.0)
        torch.testing.assert_close(actual, values, rtol=0, atol=0)

    def test_nonzero_position_rotates_query_key(self):
        values = torch.arange(32, dtype=torch.float32).reshape(2, 16) + 1
        actual = apply_qwen3_rope(values, 1, rope_theta=10_000_000.0)
        self.assertFalse(torch.equal(actual, values))
        self.assertTrue(torch.isfinite(actual).all())


class Qwen3KVCacheAttentionTests(unittest.TestCase):
    def test_causal_gqa_uses_all_appended_keys_and_normalizes_weights(self):
        query = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [1.0, -1.0]])
        key_cache = torch.tensor([
            [[1.0, 0.0]],
            [[0.0, 1.0]],
        ])
        value_cache = torch.tensor([
            [[1.0, 0.0]],
            [[0.0, 1.0]],
        ])
        output, probabilities = causal_gqa_decode_step(
            query, key_cache, value_cache,
            num_query_heads=4,
            num_kv_heads=1,
            head_dim=2,
        )
        self.assertEqual(tuple(probabilities.shape), (4, 2))
        torch.testing.assert_close(
            probabilities.sum(dim=-1),
            torch.ones(4),
            rtol=0,
            atol=1e-7,
        )
        self.assertEqual(tuple(output.shape), (8,))
        self.assertTrue(torch.isfinite(output).all())

    def test_single_key_cache_is_exactly_one_visible_value(self):
        query = torch.randn(4, 2)
        key_cache = torch.randn(1, 1, 2)
        value_cache = torch.tensor([[[2.0, 3.0]]])
        output, probabilities = causal_gqa_decode_step(
            query, key_cache, value_cache,
            num_query_heads=4,
            num_kv_heads=1,
            head_dim=2,
        )
        self.assertTrue(torch.equal(probabilities, torch.ones(4, 1)))
        expected = value_cache.repeat_interleave(4, dim=1).reshape(-1)
        torch.testing.assert_close(output, expected, rtol=0, atol=0)

    def test_rejects_invalid_kv_group_ratio(self):
        with self.assertRaises(ValueError):
            causal_gqa_decode_step(
                torch.randn(3, 2),
                torch.randn(1, 2, 2),
                torch.randn(1, 2, 2),
                num_query_heads=3,
                num_kv_heads=2,
                head_dim=2,
            )


if __name__ == "__main__":
    unittest.main()

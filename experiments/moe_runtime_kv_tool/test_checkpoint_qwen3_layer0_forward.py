import unittest

import torch

from checkpoint_qwen3_layer0_forward import rms_norm, single_token_gqa_attention


class Qwen3Layer0MathTests(unittest.TestCase):
    def test_rms_norm_matches_manual_reference(self):
        x = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float32)
        weight = torch.tensor([1.0, 0.5, 2.0, 1.5], dtype=torch.float32)
        epsilon = 1e-6
        actual = rms_norm(x, weight, epsilon)
        expected = x * torch.rsqrt(x.square().mean() + epsilon) * weight
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_single_token_gqa_repeats_kv_and_softmaxes_one_visible_key(self):
        query_heads, kv_heads, head_dim = 8, 2, 4
        query = torch.randn(query_heads, head_dim)
        key = torch.randn(kv_heads, head_dim)
        value = torch.arange(kv_heads * head_dim, dtype=torch.float32).reshape(kv_heads, head_dim)
        output, probabilities = single_token_gqa_attention(
            query, key, value,
            num_query_heads=query_heads,
            num_kv_heads=kv_heads,
            head_dim=head_dim,
        )
        expected = value.repeat_interleave(query_heads // kv_heads, dim=0).reshape(-1)
        torch.testing.assert_close(output, expected, rtol=0, atol=0)
        torch.testing.assert_close(
            probabilities,
            torch.ones(query_heads, dtype=torch.float32),
            rtol=0,
            atol=0,
        )

    def test_single_token_attention_rejects_inconsistent_head_geometry(self):
        query = torch.randn(7, 4)
        key = torch.randn(2, 4)
        value = torch.randn(2, 4)
        with self.assertRaises(ValueError):
            single_token_gqa_attention(
                query, key, value,
                num_query_heads=7,
                num_kv_heads=2,
                head_dim=4,
            )


if __name__ == "__main__":
    unittest.main()

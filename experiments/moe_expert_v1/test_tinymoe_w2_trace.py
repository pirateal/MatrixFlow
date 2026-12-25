"""Unit tests for expert-specific TinyMoE w2 activation alignment."""
import unittest
import torch

from tinymoe_w2_trace import align_expert_w2_capture


class TinyMoEW2TraceTests(unittest.TestCase):
    def test_aligns_expert_rows_with_token_slot_and_prompt(self):
        indices = torch.tensor([[2, 1], [1, 0], [2, 0]])
        weights = torch.tensor([[0.8, 0.2], [0.6, 0.4], [0.7, 0.3]])
        prompts = torch.tensor([10, 10, 11])
        tokens = torch.tensor([100, 101, 102])
        captured = [
            [torch.tensor([[20.0, 21.0], [22.0, 23.0]])],
            [torch.tensor([[10.0, 11.0], [12.0, 13.0]])],
            [torch.tensor([[30.0, 31.0], [32.0, 33.0]])],
        ]
        result = align_expert_w2_capture(
            indices, weights, prompts, tokens, captured, intermediate_size=2
        )
        self.assertEqual(result["activations"].shape, (6, 2))
        self.assertEqual(result["expert_ids"].tolist(), [0, 0, 1, 1, 2, 2])
        self.assertEqual(result["token_ids"].tolist(), [101, 102, 101, 100, 100, 102])
        self.assertEqual(result["prompt_ids"].tolist(), [10, 11, 10, 10, 10, 11])
        self.assertEqual(result["top_k_slots"].tolist(), [1, 1, 0, 1, 0, 0])
        self.assertTrue(torch.allclose(
            result["routing_weights"], torch.tensor([0.4, 0.3, 0.6, 0.2, 0.8, 0.7])
        ))
        self.assertTrue(torch.equal(
            result["activations"],
            torch.tensor([
                [20.0, 21.0], [22.0, 23.0],
                [10.0, 11.0], [12.0, 13.0],
                [30.0, 31.0], [32.0, 33.0],
            ]),
        ))

    def test_empty_expert_is_retained_as_no_rows(self):
        indices = torch.tensor([[0, 1], [1, 0]])
        weights = torch.tensor([[0.5, 0.5], [0.7, 0.3]])
        result = align_expert_w2_capture(
            indices, weights, torch.tensor([0, 1]), torch.tensor([5, 6]),
            [[torch.zeros((2, 4))], [torch.ones((2, 4))], []], intermediate_size=4
        )
        self.assertEqual(result["activations"].shape, (4, 4))
        self.assertEqual(result["expert_ids"].tolist(), [0, 0, 1, 1])
        self.assertNotIn(2, result["expert_ids"].tolist())

    def test_padded_dispatch_rows_are_checked_then_filtered(self):
        indices = torch.tensor([[0, 1], [1, 0]])
        weights = torch.tensor([[0.6, 0.4], [0.7, 0.3]])
        prompts = torch.tensor([4, 4])
        # Token 0 is valid; token 1 is a padded sequence position.
        tokens = torch.tensor([10, -1])
        captured = [
            [torch.tensor([[1.0, 2.0], [3.0, 4.0]])],
            [torch.tensor([[5.0, 6.0], [7.0, 8.0]])],
        ]
        result = align_expert_w2_capture(
            indices, weights, prompts, tokens, captured, intermediate_size=2
        )
        self.assertEqual(result["expert_ids"].tolist(), [0, 1])
        self.assertEqual(result["token_ids"].tolist(), [10, 10])
        self.assertEqual(result["top_k_slots"].tolist(), [0, 1])
        self.assertEqual(result["activations"].shape, (2, 2))

    def test_missing_or_extra_hook_rows_are_rejected(self):
        indices = torch.tensor([[0, 1], [1, 0]])
        weights = torch.full((2, 2), 0.5)
        metadata = (torch.tensor([0, 1]), torch.tensor([0, 1]))
        missing = [[torch.ones(1, 3)], [torch.ones(2, 3)]]
        with self.assertRaisesRegex(ValueError, "captured 1 w2 rows"):
            align_expert_w2_capture(indices, weights, *metadata, missing, intermediate_size=3)
        extra = [[torch.ones(3, 3)], [torch.ones(2, 3)]]
        with self.assertRaisesRegex(ValueError, "captured 3 w2 rows"):
            align_expert_w2_capture(indices, weights, *metadata, extra, intermediate_size=3)

    def test_invalid_shapes_and_router_weights_are_rejected(self):
        with self.assertRaises(ValueError):
            align_expert_w2_capture(
                torch.tensor([0, 1]), torch.ones(2, 1),
                torch.tensor([0, 1]), torch.tensor([0, 1]),
                [[], []], intermediate_size=3
            )
        with self.assertRaises(ValueError):
            align_expert_w2_capture(
                torch.tensor([[0, 1]]), torch.tensor([[float("nan"), 0.0]]),
                torch.tensor([0]), torch.tensor([0]), [[], []], intermediate_size=3
            )


if __name__ == "__main__":
    unittest.main()

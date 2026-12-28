import json
import struct
import unittest

from checkpoint_metadata import (
    CheckpointMetadataError,
    safetensors_header_from_bytes,
    validate_checkpoint_metadata,
)


class SafetensorsHeaderTests(unittest.TestCase):
    def test_parse_header_shapes_and_dtype(self):
        header = {
            "__metadata__": {"format": "pt"},
            "layer.weight": {"dtype": "BF16", "shape": [3, 4], "data_offsets": [0, 24]},
        }
        payload = json.dumps(header, separators=(",", ":")).encode()
        parsed = safetensors_header_from_bytes(struct.pack("<Q", len(payload)) + payload)
        self.assertEqual(parsed["layer.weight"], {"shape": [3, 4], "dtype": "BF16", "data_offsets": [0, 24]})

    def test_reject_truncated_header(self):
        with self.assertRaises(CheckpointMetadataError):
            safetensors_header_from_bytes(b"\x08\x00\x00")


class CheckpointCrossCheckTests(unittest.TestCase):
    def fixture(self):
        config = {
            "model_type": "qwen3_moe",
            "hidden_size": 4,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 2,
            "num_experts": 1,
            "num_experts_per_tok": 1,
            "moe_intermediate_size": 3,
            "max_position_embeddings": 128,
        }
        shapes = {
            "model.layers.0.self_attn.q_proj.weight": [4, 4],
            "model.layers.0.self_attn.k_proj.weight": [2, 4],
            "model.layers.0.self_attn.v_proj.weight": [2, 4],
            "model.layers.0.self_attn.o_proj.weight": [4, 4],
            "model.layers.0.mlp.gate.weight": [1, 4],
            "model.layers.0.mlp.experts.0.gate_proj.weight": [3, 4],
            "model.layers.0.mlp.experts.0.up_proj.weight": [3, 4],
            "model.layers.0.mlp.experts.0.down_proj.weight": [4, 3],
        }
        weight_map = {}
        headers = {"part-1.safetensors": {}, "part-2.safetensors": {}}
        for index, (name, shape) in enumerate(shapes.items()):
            shard = "part-1.safetensors" if index % 2 == 0 else "part-2.safetensors"
            weight_map[name] = shard
            headers[shard][name] = {"shape": shape, "dtype": "BF16"}
        return config, weight_map, headers

    def test_validates_shapes_and_expert_inventory(self):
        config, weight_map, headers = self.fixture()
        report = validate_checkpoint_metadata(
            config, weight_map, headers, repo_id="test/model",
            revision="a" * 40, total_size=1024,
        )
        self.assertEqual(report["kv_bytes_per_token_fp16"], 8)
        self.assertEqual(report["query_projection_size"], 4)
        self.assertEqual(report["tensor_count"], 8)
        self.assertEqual(report["shard_count"], 2)
        self.assertEqual(report["expert_layer_groups_verified"], 1)
        self.assertFalse(report["weight_payloads_downloaded"])
        self.assertEqual(report["index_header_consistency"], "passed")

    def test_rejects_attention_shape_mismatch(self):
        config, weight_map, headers = self.fixture()
        headers["part-1.safetensors"]["model.layers.0.self_attn.q_proj.weight"]["shape"] = [5, 4]
        with self.assertRaisesRegex(CheckpointMetadataError, "shape mismatch"):
            validate_checkpoint_metadata(config, weight_map, headers)

    def test_rejects_missing_expert_projection(self):
        config, weight_map, headers = self.fixture()
        name = "model.layers.0.mlp.experts.0.down_proj.weight"
        del weight_map[name]
        del headers["part-2.safetensors"][name]
        with self.assertRaises(CheckpointMetadataError):
            validate_checkpoint_metadata(config, weight_map, headers)


if __name__ == "__main__":
    unittest.main()

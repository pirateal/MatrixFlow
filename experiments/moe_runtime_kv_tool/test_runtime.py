import unittest
from dataclasses import replace

from moe_runtime import (
    CacheCapacityError, CacheTier, ExpertShardMap, ExpertWeightCache, MIXTRAL_8X7B,
    OLMOE_1B_7B, QWEN3_30B_A3B_INSTRUCT_2507, PagedKVCache, TopKRouter,
)
from tool_runtime import (build_demo_registry, ToolCallController, ToolCallError, Qwen3ToolCallController, parse_qwen3_tool_calls)


class ModelProfileTests(unittest.TestCase):
    def test_mixtral_kv_and_expert_accounting(self):
        self.assertEqual(MIXTRAL_8X7B.kv_bytes_per_token, 128 * 1024)
        self.assertEqual(MIXTRAL_8X7B.kv_bytes_for_tokens(32768), 4 * 1024**3)
        self.assertEqual(MIXTRAL_8X7B.kv_bytes_for_tokens(131072), 16 * 1024**3)
        self.assertEqual(MIXTRAL_8X7B.active_expert_bytes_per_layer,
                         2 * MIXTRAL_8X7B.expert_bytes_per_layer)

    def test_olmoe_kv_accounting(self):
        self.assertEqual(OLMOE_1B_7B.kv_bytes_per_token, 128 * 1024)
        self.assertEqual(OLMOE_1B_7B.experts, 64)
        self.assertEqual(OLMOE_1B_7B.top_k, 8)

    def test_qwen3_30b_a3b_256k_kv(self):
        profile = QWEN3_30B_A3B_INSTRUCT_2507
        self.assertEqual(profile.kv_bytes_per_token, 96 * 1024)
        self.assertEqual(profile.kv_bytes_for_tokens(131072), 12 * 1024**3)
        self.assertEqual(profile.kv_bytes_for_tokens(262144), 24 * 1024**3)
        self.assertEqual(profile.experts, 128)
        self.assertEqual(profile.top_k, 8)
        self.assertEqual(profile.query_projection_size, 4096)

    def test_qwen_kv_precision_capacity_scenarios(self):
        fp16 = QWEN3_30B_A3B_INSTRUCT_2507
        int8 = replace(fp16, kv_bytes=1.0)
        fp4 = replace(fp16, kv_bytes=0.5)
        self.assertEqual(fp16.kv_bytes_for_tokens(262144), 24 * 1024**3)
        self.assertEqual(int8.kv_bytes_for_tokens(262144), 12 * 1024**3)
        self.assertEqual(fp4.kv_bytes_for_tokens(262144), 6 * 1024**3)

    def test_invalid_profile_rejected(self):
        with self.assertRaises(ValueError):
            type(MIXTRAL_8X7B)(
                name="bad", layers=1, hidden_size=10, attention_heads=2,
                kv_heads=1, head_dim=4, experts=2, top_k=3,
                expert_intermediate=8,
            )


class PagedKVTests(unittest.TestCase):
    def make_cache(self):
        return PagedKVCache(
            kv_bytes_per_token=1024, page_tokens=4,
            tier_capacities={
                CacheTier.LOCAL: 4096,
                CacheTier.HOST: 8192,
                CacheTier.NVME: 16384,
                CacheTier.REMOTE: 0,
            },
        )

    def test_append_and_tier_spill(self):
        cache = self.make_cache()
        cache.create_sequence("s")
        cache.append("s", 13)
        stats = cache.stats()
        self.assertEqual(stats["logical_tokens"], 13)
        self.assertEqual(stats["physical_pages"], 4)
        self.assertEqual(stats["physical_bytes"], 16384)
        self.assertEqual(stats["tier_used_bytes"]["local"], 4096)
        self.assertEqual(stats["tier_used_bytes"]["host"], 8192)
        self.assertEqual(stats["tier_used_bytes"]["nvme"], 4096)

    def test_prefix_share_and_copy_on_write(self):
        cache = self.make_cache()
        cache.create_sequence("parent")
        cache.append("parent", 6)
        cache.fork_prefix("parent", "child")
        self.assertEqual(cache.stats()["physical_pages"], 2)
        cache.append("child", 1)
        self.assertEqual(cache.sequence_tokens["child"], 7)
        self.assertEqual(cache.sequence_tokens["parent"], 6)
        self.assertNotEqual(cache.sequences["child"][-1], cache.sequences["parent"][-1])
        self.assertEqual(cache.stats()["physical_pages"], 3)
        cache.release("child")
        cache.release("parent")
        self.assertEqual(cache.stats()["physical_bytes"], 0)

    def test_capacity_failure_is_explicit(self):
        cache = PagedKVCache(1024, 4, {tier: 0 for tier in CacheTier})
        cache.create_sequence("s")
        with self.assertRaises(CacheCapacityError):
            cache.append("s", 1)

    def test_partial_prefix_is_copied(self):
        cache = self.make_cache()
        cache.create_sequence("a")
        cache.append("a", 6)
        cache.fork_prefix("a", "b", 5)
        self.assertEqual(cache.sequence_tokens["b"], 5)
        self.assertEqual(cache.stats()["physical_pages"], 3)


class RouterAndExpertCacheTests(unittest.TestCase):
    def test_top_k_is_stable_and_normalized(self):
        selected = TopKRouter.route([0.1, 2.0, 2.0, -1.0], 2)
        self.assertEqual([e for e, _ in selected], [1, 2])
        self.assertAlmostEqual(sum(w for _, w in selected), 1.0)

    def test_batch_dispatch(self):
        grouped = TopKRouter.dispatch([[3, 1, 0], [0, 4, 2]], 2)
        self.assertEqual(set(grouped), {0, 1, 2})
        self.assertEqual(len(grouped[0]), 1)

    def test_distributed_expert_shard_plan(self):
        shard_map = ExpertShardMap(num_experts=128, workers=4)
        logits = [float(128 - expert) for expert in range(128)]
        plan = shard_map.plan([logits], top_k=8, hidden_size=2048)
        self.assertEqual(plan["assignments"], 8)
        self.assertEqual(plan["unique_workers_per_token"], [4])
        self.assertEqual(plan["activation_bytes_sent"], 4 * 2048 * 2)
        self.assertEqual(plan["partial_output_bytes_returned"], 4 * 2048 * 2)
        self.assertEqual(sum(plan["worker_expert_counts"].values()), 8)

    def test_expert_cache_lru(self):
        cache = ExpertWeightCache(110)
        cache.access(0, 60)
        cache.access(1, 40)
        cache.access(0, 60)
        cache.access(2, 50)
        self.assertEqual(cache.stats()["resident_experts"], [0, 2])
        self.assertEqual(cache.stats()["evictions"], 1)


class ToolCallTests(unittest.TestCase):
    def test_tool_call_then_final(self):
        controller = ToolCallController(build_demo_registry())
        responses = iter([
            '{"type":"tool_call","id":"c1","name":"calculator","arguments":{"a":20,"b":22,"op":"add"}}',
            '{"type":"final","text":"The result is 42."}',
        ])
        result = controller.run_turn(lambda history: next(responses))
        self.assertEqual(result["status"], "complete")
        self.assertEqual(result["tool_calls"], 1)
        self.assertEqual(result["messages"][-1]["content"]["result"]["value"], 42.0)

    def test_unknown_tool_rejected(self):
        with self.assertRaises(ToolCallError):
            build_demo_registry().execute({"id": "x", "name": "shell", "arguments": {}})

    def test_bad_arguments_rejected(self):
        with self.assertRaises(ToolCallError):
            build_demo_registry().execute({
                "id": "x", "name": "calculator",
                "arguments": {"a": 1, "b": 2, "op": "add", "code": "not allowed"},
            })

    def test_qwen3_parallel_tool_calls_and_resume(self):
        controller = Qwen3ToolCallController(build_demo_registry())
        responses = iter([
            '<think>Need two calculations.</think>'
            '<tool_call>{"name":"calculator","arguments":{"a":20,"b":22,"op":"add"}}</tool_call>'
            '<tool_call>{"name":"calculator","arguments":{"a":6,"b":7,"op":"multiply"}}</tool_call>',
            "Both calculations are complete.",
        ])
        result = controller.run_turn(lambda history: next(responses))
        self.assertEqual(result["status"], "complete")
        self.assertEqual(result["tool_calls"], 2)
        self.assertEqual(result["text"], "Both calculations are complete.")
        self.assertEqual(result["messages"][-1]["role"], "user")
        self.assertEqual(result["messages"][-1]["content"].count("<tool_response>"), 2)

    def test_qwen3_malformed_tool_json_rejected(self):
        with self.assertRaises(ToolCallError):
            parse_qwen3_tool_calls('<tool_call>{"name":"calculator",}</tool_call>')

    def test_qwen3_arguments_must_be_object(self):
        with self.assertRaises(ToolCallError):
            parse_qwen3_tool_calls(
                '<tool_call>{"name":"calculator","arguments":"{}"}</tool_call>'
            )

    def test_tool_call_limit(self):
        controller = ToolCallController(build_demo_registry(), max_tool_calls=1)
        response = '{"type":"tool_call","id":"c","name":"calculator","arguments":{"a":1,"b":2,"op":"add"}}'
        with self.assertRaises(ToolCallError):
            controller.run_turn(lambda history: response)


if __name__ == "__main__":
    unittest.main()

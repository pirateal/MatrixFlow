import tempfile
import unittest
from pathlib import Path

from model_cache_policy import CachePolicyError, ModelCacheIndex


class ModelCacheIndexTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.index = ModelCacheIndex(Path(self.tmp.name) / "cache-index.sqlite3")
        self.receipts = []
        for i, stamp in enumerate((10, 20, 30)):
            receipt = {
                "blob_id": f"hf-model-{i}", "repository": "org/model",
                "revision": "abc123", "filename": f"weights-{i}.safetensors",
                "size_bytes": 100, "sha256": f"{i:064x}",
                "primary_node": "worker-a", "replica_nodes": ["worker-b"],
            }
            self.index.register(receipt, now=stamp)
            self.receipts.append(receipt)

    def tearDown(self):
        self.tmp.cleanup()

    def test_register_and_touch_track_worker_local_lru(self):
        rows = self.index.get("hf-model-0")
        self.assertEqual({row["node"] for row in rows}, {"worker-a", "worker-b"})
        self.assertTrue(self.index.touch("hf-model-0", "worker-a", now=40))
        self.assertEqual(
            next(row for row in self.index.get("hf-model-0") if row["node"] == "worker-a")["last_access"],
            40,
        )
        self.assertFalse(self.index.touch("absent", "worker-a", now=50))

    def test_pin_protects_model_from_lru_eviction(self):
        self.index.pin("hf-model-0", "worker-a")
        self.index.set_node_policy("worker-a", quota_bytes=200, measured_used_bytes=300, now=50)
        plan = self.index.eviction_plan("worker-a")
        self.assertEqual([entry["blob_id"] for entry in plan["evictions"]], ["hf-model-1"])
        self.assertTrue(plan["fits"])
        self.assertEqual(plan["planned_reclaim_bytes"], 100)

    def test_lru_plan_reclaims_oldest_unpinned_entries_first(self):
        self.index.set_node_policy("worker-a", quota_bytes=200, measured_used_bytes=300, now=50)
        plan = self.index.eviction_plan("worker-a", incoming_bytes=50)
        self.assertTrue(plan["fits"])
        self.assertEqual([entry["blob_id"] for entry in plan["evictions"]], ["hf-model-0", "hf-model-1"])
        self.assertEqual(plan["planned_reclaim_bytes"], 200)

    def test_pinned_entries_are_not_evicted(self):
        for receipt in self.receipts:
            self.index.pin(receipt["blob_id"], "worker-a")
        self.index.set_node_policy("worker-a", quota_bytes=0, measured_used_bytes=300)
        plan = self.index.eviction_plan("worker-a")
        self.assertFalse(plan["fits"])
        self.assertEqual(plan["evictions"], [])

    def test_replica_health_filters_unhealthy_workers(self):
        self.index.mark_replica_health("hf-model-0", "worker-b", False, now=60)
        self.assertEqual(self.index.healthy_nodes("hf-model-0"), ["worker-a"])
        self.index.set_node_policy("worker-a", healthy=False)
        self.assertEqual(self.index.healthy_nodes("hf-model-0"), [])

    def test_capacity_latency_ranking(self):
        self.index.set_node_policy("worker-a", 1000, 100, 8.0)
        self.index.set_node_policy("worker-b", 2000, 300, 3.0)
        self.index.set_node_policy("worker-c", 1000, 950, 1.0)
        ranked = self.index.rank_nodes(required_bytes=500)
        self.assertEqual([item["node"] for item in ranked], ["worker-b", "worker-a"])
        self.assertEqual(self.index.rank_nodes(required_bytes=500, exclude=["worker-b"])[0]["node"], "worker-a")

    def test_policy_requires_real_usage_measurements(self):
        with self.assertRaises(CachePolicyError):
            self.index.eviction_plan("unconfigured")

    def test_invalid_policy_values_rejected(self):
        with self.assertRaises(ValueError):
            self.index.set_node_policy("worker-a", quota_bytes=-1)
        with self.assertRaises(ValueError):
            self.index.register({"blob_id": "bad"})



    def test_lru_plan_never_selects_last_healthy_replica(self):
        self.index.mark_replica_health("hf-model-0", "worker-b", False, now=40)
        self.index.set_node_policy(
            "worker-a", quota_bytes=0, measured_used_bytes=100, now=50,
        )
        plan = self.index.eviction_plan("worker-a")
        self.assertFalse(plan["fits"])
        self.assertEqual(plan["evictions"], [])
        self.assertEqual(plan["planned_reclaim_bytes"], 0)

if __name__ == "__main__":
    unittest.main()

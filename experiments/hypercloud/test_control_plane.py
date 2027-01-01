#!/usr/bin/env python3
"""Tests for the Hypercloud facade; uses the existing HardwarePool state machine."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))
sys.path.insert(0, str(ROOT))

from hardware_pool.pool_manager import HardwarePool
from control_plane import HypercloudControlPlane


def inventory(architecture="x86_64"):
    return {"cpu": {"architecture": architecture, "cache": []},
            "memory": {"memtotal_bytes": 1024 * 1024 * 1024}}


class HypercloudControlPlaneTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.pool = HardwarePool(Path(self.tmp.name) / "pool.sqlite3",
                                 active_capacity=2, standby_capacity=1)
        self.api = HypercloudControlPlane(self.pool)
        self.pool.register("node-x86", inventory(), ["fp4.vector_add"])
        self.pool.register("node-arm", inventory("aarch64"), ["system.inspect"])

    def tearDown(self):
        self.tmp.cleanup()

    def test_nodes_and_services_are_views_over_pool(self):
        nodes = self.api.nodes_list()["nodes"]
        self.assertEqual({n["node_id"] for n in nodes}, {"node-x86", "node-arm"})
        services = {s["service"]: s for s in self.api.services_list()["services"]}
        self.assertEqual(services["compute.fp4.vector_add"]["ready_nodes"], ["node-x86"])
        self.assertEqual(services["system.inspect"]["ready_nodes"], ["node-arm"])

    def test_submit_uses_existing_pool_task_queue(self):
        submitted = self.api.task_submit(
            "compute.fp4.vector_add",
            {"a": [1, 2], "b": [3, 4]},
            task_id="hc-test-1",
        )
        self.assertEqual(submitted["task"]["status"], "queued")
        claimed = self.pool.claim("node-x86")
        self.assertEqual(claimed["task_id"], "hc-test-1")
        self.assertEqual(claimed["capability"], "fp4.vector_add")
        self.assertEqual(self.api.task_status("hc-test-1")["task"]["status"], "leased")

    def test_unknown_service_is_default_deny(self):
        with self.assertRaises(PermissionError):
            self.api.task_submit("compute.arbitrary_shell", {}, task_id="hc-denied")

    def test_ai_chat_service_is_advertised_only_by_capable_workers(self):
        before = {s["service"]: s for s in self.api.services_list()["services"]}\n        self.assertFalse(before["ai.inference.chat"]["available"])
        self.pool.register("node-ai", inventory(), ["ai.inference.chat"])
        services = {s["service"]: s for s in self.api.services_list()["services"]}
        self.assertEqual(services["ai.inference.chat"]["ready_nodes"], ["node-ai"])
        submitted = self.api.task_submit(
            "ai.inference.chat", {"request_id": "chat-1"}, task_id="hc-ai-chat-1"
        )
        self.assertEqual(submitted["task"]["capability"], "ai.inference.chat")

    def test_duplicate_task_id_is_rejected_by_existing_pool(self):
        self.api.task_submit("compute.fp4.vector_add", {}, task_id="hc-duplicate")
        with self.assertRaises(ValueError):
            self.api.task_submit("compute.fp4.vector_add", {}, task_id="hc-duplicate")

    def test_unknown_capabilities_are_reported_not_exposed(self):
        self.pool.register("node-extra", inventory(), ["experimental.unknown"])
        self.assertIn("experimental.unknown",
                      self.api.services_list()["unmapped_capabilities"])

    def test_task_backlog_activates_registered_standby_worker(self):
        standby = self.pool.register("node-standby", inventory("aarch64"),
                                     ["fp4.vector_add"])
        self.assertEqual(standby["role"], "standby")
        submitted = None
        for index in range(4):
            submitted = self.api.task_submit(
                "compute.fp4.vector_add",
                {"a": [index], "b": [1]},
                task_id=f"hc-burst-{index}",
            )
        self.assertEqual(submitted["elastic"]["action"], "scale_up")
        self.assertEqual(self.pool.active_capacity, 3)
        self.assertEqual(self.pool.worker("node-standby")["role"], "active")

    def test_status_snapshot_exposes_elastic_capacity(self):
        snapshot = self.api.status_snapshot()
        self.assertEqual(snapshot["elastic"]["minimum_active"], 2)
        self.assertEqual(snapshot["elastic"]["maximum_active"], 3)
        self.assertEqual(snapshot["elastic"]["active_online"], 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)

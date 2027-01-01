"""Qualification tests for Hypercloud demand-driven worker scaling."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from pool_manager import HardwarePool
from elastic_scaler import ElasticScaler


def inventory(architecture: str = "x86_64") -> dict:
    return {
        "cpu": {
            "architecture": architecture,
            "cache": [{"level": 3, "size_bytes": 32 * 1024 * 1024}],
        },
        "memory": {"memtotal_bytes": 8 * 1024 * 1024 * 1024},
    }


class ElasticScalerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.db = Path(self.tmp.name) / "pool.sqlite3"
        self.pool = HardwarePool(
            self.db, active_capacity=4, standby_capacity=4,
            heartbeat_timeout=10000, lease_seconds=100,
        )
        for index in range(8):
            arch = "aarch64" if index % 2 else "x86_64"
            self.pool.register(f"worker-{index}", inventory(arch),
                               ["fp4.vector_add"], now=1000)
        self.scaler = ElasticScaler(
            self.pool, scale_up_queue_threshold=4,
            idle_timeout_seconds=5, cooldown_seconds=0,
        )

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def enqueue(self, count: int = 4) -> None:
        for index in range(count):
            self.pool.submit(
                f"task-{index}", "fp4.vector_add",
                {"a": [index, 1], "b": [2, 3]}, now=1001,
            )

    def test_backlog_promotes_four_standbys_and_respects_maximum(self) -> None:
        before = self.pool.snapshot(now=1001)["pool"]
        self.assertEqual(before["active_online"], 4)
        self.assertEqual(before["standby_online"], 4)
        self.enqueue(8)

        result = self.scaler.evaluate(now=1002)
        self.assertEqual(result["action"], "scale_up")
        self.assertEqual(result["target_active"], 8)
        self.assertEqual(result["active_online"], 8)
        self.assertEqual(result["standby_online"], 0)
        self.assertEqual(result["maximum_active"], 8)

    def test_scale_down_waits_for_idle_window_and_restores_standbys(self) -> None:
        self.enqueue(4)
        self.assertEqual(self.scaler.evaluate(now=1002)["action"], "scale_up")

        # Finish the bounded task set using the promoted workers.
        for index in range(8):
            worker_id = f"worker-{index}"
            lease = self.pool.claim(worker_id, now=1003 + index)
            if lease:
                output = [
                    (a + b) % 16
                    for a, b in zip(lease["payload"]["a"], lease["payload"]["b"])
                ]
                self.pool.complete(worker_id, lease["task_id"], lease["lease_token"],
                                   {"output": output}, now=1010 + index)

        first_idle = self.scaler.evaluate(now=1020)
        self.assertEqual(first_idle["action"], "idle_wait")
        self.assertEqual(first_idle["target_active"], 8)
        down = self.scaler.evaluate(now=1026)
        self.assertEqual(down["action"], "scale_down")
        self.assertEqual(down["target_active"], 4)
        self.assertEqual(down["active_online"], 4)
        self.assertEqual(down["standby_online"], 4)

    def test_busy_worker_drains_without_losing_its_lease(self) -> None:
        self.pool.set_active_capacity(8, now=1002)
        self.pool.submit("drain-task", "fp4.vector_add", {"a": [1], "b": [2]}, now=1003)
        lease = self.pool.claim("worker-7", now=1004)
        self.assertIsNotNone(lease)

        down = self.pool.set_active_capacity(4, now=1005)
        self.assertEqual(down["pool"]["active_online"], 4)
        self.assertEqual(self.pool.worker("worker-7")["role"], "draining")
        self.assertIsNone(self.pool.claim("worker-7", now=1006))

        completed = self.pool.complete(
            "worker-7", "drain-task", lease["lease_token"],
            {"output": [3]}, now=1007,
        )
        self.assertEqual(completed["status"], "completed")
        settled = self.pool.snapshot(now=1008)
        self.assertEqual(self.pool.worker("worker-7")["role"], "standby")
        self.assertEqual(settled["pool"]["draining_online"], 0)

    def test_scale_up_can_cancel_a_pending_drain(self) -> None:
        self.pool.set_active_capacity(8, now=1002)
        self.pool.submit("held-task", "fp4.vector_add", {"a": [1], "b": [2]}, now=1003)
        lease = self.pool.claim("worker-7", now=1004)
        self.pool.set_active_capacity(4, now=1005)
        self.assertEqual(self.pool.worker("worker-7")["role"], "draining")

        burst = self.pool.set_active_capacity(8, now=1006)
        self.assertEqual(self.pool.worker("worker-7")["role"], "active")
        self.assertEqual(burst["pool"]["active_online"], 8)
        self.assertEqual(
            self.pool.complete("worker-7", "held-task", lease["lease_token"],
                               {"output": [3]}, now=1007)["status"],
            "completed",
        )

    def test_separate_pool_instance_observes_updated_sqlite_target(self) -> None:
        observer = HardwarePool(
            self.db, active_capacity=4, standby_capacity=4,
            heartbeat_timeout=10000, lease_seconds=100,
        )
        self.pool.set_active_capacity(8, now=1002)
        snapshot = observer.snapshot(now=1003)
        self.assertEqual(observer.active_capacity, 8)
        self.assertEqual(snapshot["pool"]["active_online"], 8)

    def test_active_target_survives_controller_restart(self) -> None:
        self.pool.set_active_capacity(8, now=1002)
        reopened = HardwarePool(
            self.db, active_capacity=4, standby_capacity=4,
            heartbeat_timeout=10000, lease_seconds=100,
        )
        snapshot = reopened.snapshot(now=1003)
        self.assertEqual(reopened.active_capacity, 8)
        self.assertEqual(snapshot["pool"]["active_online"], 8)

    def test_invalid_capacity_is_rejected(self) -> None:
        for target in (0, 9, -1, True):
            with self.subTest(target=target):
                with self.assertRaises(ValueError):
                    self.pool.set_active_capacity(target, now=1001)


if __name__ == "__main__":
    unittest.main(verbosity=2)

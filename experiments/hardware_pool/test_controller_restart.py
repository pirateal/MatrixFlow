import tempfile
import unittest
from pathlib import Path

from pool_manager import HardwarePool


class ControllerRestartPersistenceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp.name) / "controller-state.sqlite3"
        self.inventory = {
            "cpu": {
                "architecture": "x86_64",
                "cache": [{"level": 3, "size_bytes": 8 * 1024 * 1024}],
            }
        }

    def tearDown(self):
        self.tmp.cleanup()

    def test_completed_work_survives_controller_object_replacement(self):
        first = HardwarePool(self.db_path, active_capacity=1, standby_capacity=1)
        first.register("active-1", self.inventory, ["fp4.vector_add"], now=100)
        first.submit("completed-before-restart", "fp4.vector_add",
                     {"input": [1, 2]}, now=101)
        lease = first.claim("active-1", now=102)
        self.assertIsNotNone(lease)
        expected = {"status": "success", "output": {"sha256": "a" * 64}}
        first.complete("active-1", lease["task_id"], lease["lease_token"],
                       expected, now=103)

        # A new manager instance models a replacement controller process
        # opening the same restored SQLite database.
        replacement = HardwarePool(self.db_path, active_capacity=1, standby_capacity=1)
        task = replacement.task("completed-before-restart")
        self.assertEqual(task["status"], "completed")
        self.assertEqual(task["result"], expected)
        self.assertEqual(task["attempts"], 1)


    def test_rejoining_workers_never_exceed_active_capacity(self):
        pool = HardwarePool(self.db_path, active_capacity=4, standby_capacity=4,
                            heartbeat_timeout=5, lease_seconds=30)
        for i in range(1, 9):
            pool.register(f"worker-{i}", self.inventory, ["fp4.vector_add"], now=100)
        # Lose one active worker while the other seven remain healthy. A
        # standby is promoted, leaving five historical active-role identities.
        for i in range(2, 9):
            pool.heartbeat(f"worker-{i}", now=107)
        state = pool.snapshot(now=108)
        self.assertEqual(state["pool"]["active_online"], 4)
        self.assertTrue(any(w["promoted_at"] is not None for w in state["workers"]))
        # Controller downtime then makes every heartbeat stale.
        pool.snapshot(now=114)
        for i in range(1, 9):
            pool.register(f"worker-{i}", self.inventory, ["fp4.vector_add"], now=115)
            state = pool.snapshot(now=115)
            self.assertLessEqual(state["pool"]["active_online"], 4)
            self.assertLessEqual(state["pool"]["standby_online"], 4)
        final = pool.snapshot(now=115)
        self.assertEqual(final["pool"]["active_online"], 4)
        self.assertEqual(final["pool"]["standby_online"], 4)

    def test_replacement_controller_recovers_orphaned_lease(self):
        first = HardwarePool(self.db_path, active_capacity=1, standby_capacity=1,
                             heartbeat_timeout=5, lease_seconds=30)
        first.register("active-1", self.inventory, ["fp4.vector_add"], now=100)
        first.register("standby-1", self.inventory, ["fp4.vector_add"], now=100)
        first.submit("in-flight-at-restart", "fp4.vector_add", {"input": [3]},
                     max_attempts=3, now=101)
        lease = first.claim("active-1", now=102)
        self.assertIsNotNone(lease)

        # Keep the warm standby alive while the active worker is lost.
        first.heartbeat("standby-1", now=107)

        # Simulate a controller restart after the active worker has gone silent.
        replacement = HardwarePool(self.db_path, active_capacity=1, standby_capacity=1,
                                   heartbeat_timeout=5, lease_seconds=30)
        state = replacement.snapshot(now=108)
        self.assertEqual(state["pool"]["active_online"], 1)
        promoted = next(w for w in state["workers"] if w["worker_id"] == "standby-1")
        self.assertEqual(promoted["role"], "active")
        self.assertIsNotNone(promoted["promoted_at"])
        recovered = replacement.task("in-flight-at-restart")
        self.assertEqual(recovered["status"], "queued")
        self.assertEqual(recovered["attempts"], 1)

        retry = replacement.claim("standby-1", now=109)
        self.assertIsNotNone(retry)
        self.assertEqual(retry["task_id"], "in-flight-at-restart")
        self.assertEqual(retry["attempt"], 2)
        self.assertNotEqual(retry["lease_token"], lease["lease_token"])


if __name__ == "__main__":
    unittest.main()

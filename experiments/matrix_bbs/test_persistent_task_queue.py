"""Restart and lease-recovery tests for the persistent Matrix BBS task queue."""
import sqlite3
import tempfile
import unittest
from pathlib import Path

from task_queue import TaskQueue


ADMIN = {"name": "HUMAN-ADMIN", "kind": "human", "role": "admin"}


class PersistentTaskQueueTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = str(Path(self.tmp.name) / "state" / "matrix_bbs.sqlite3")
        self.queue = TaskQueue(self.db_path)

    def tearDown(self):
        self.tmp.cleanup()

    def create_task(self):
        return self.queue.create(
            ADMIN, "persistence-test", "survive restart",
            {"operation": "sum_i64", "values": [2, 3, 5]},
        )

    def test_queued_task_survives_queue_reopen(self):
        task = self.create_task()
        reopened = TaskQueue(self.db_path)
        rows = reopened.list(project="persistence-test")
        self.assertEqual([row["id"] for row in rows], [task["id"]])
        self.assertEqual(rows[0]["payload"]["values"], [2, 3, 5])
        self.assertEqual(rows[0]["status"], "created")

    def test_expired_lease_is_reclaimed_and_old_token_is_fenced(self):
        task = self.create_task()
        first = self.queue.claim("worker-a", lease_seconds=15)
        self.assertEqual(first["id"], task["id"])

        # Simulate worker loss without waiting for the wall-clock lease.
        with sqlite3.connect(self.db_path) as db:
            db.execute(
                "UPDATE tasks SET lease_expires_at=? WHERE id=?",
                (0, task["id"]),
            )
            db.commit()

        second = TaskQueue(self.db_path).claim("worker-b", lease_seconds=30)
        self.assertEqual(second["id"], task["id"])
        self.assertEqual(second["assigned_to"], "worker-b")
        self.assertEqual(second["attempts"], 2)

        with self.assertRaisesRegex(PermissionError, "LEASE_EXPIRED|INVALID_LEASE_TOKEN|TASK_OWNED_BY_ANOTHER_WORKER"):
            self.queue.submit(task["id"], first["lease_token"], {"ok": True}, worker="worker-a")

        accepted = self.queue.submit(
            task["id"], second["lease_token"], {"ok": True, "value": 10},
            worker="worker-b",
        )
        self.assertEqual(accepted["status"], "submitted")
        self.assertEqual(accepted["result"]["value"], 10)

    def test_submitted_result_survives_queue_reopen(self):
        task = self.create_task()
        lease = self.queue.claim("worker-a")
        self.queue.heartbeat(task["id"], lease["lease_token"], worker="worker-a")
        self.queue.submit(
            task["id"], lease["lease_token"], {"ok": True, "digest": "abc123"},
            worker="worker-a",
        )
        reopened = TaskQueue(self.db_path)
        stored = reopened.list(project="persistence-test")[0]
        self.assertEqual(stored["status"], "submitted")
        self.assertEqual(stored["result"]["digest"], "abc123")

    def test_second_worker_cannot_steal_unexpired_lease(self):
        task = self.create_task()
        first = self.queue.claim("worker-a", lease_seconds=60)
        second = TaskQueue(self.db_path).claim("worker-b", lease_seconds=60)
        self.assertIsNone(second)
        self.assertEqual(first["id"], task["id"])


if __name__ == "__main__":
    unittest.main()

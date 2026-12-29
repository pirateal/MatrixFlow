import tempfile
import time
import unittest
from pathlib import Path

from task_queue import TaskQueue


class TaskQueueTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.queue = TaskQueue(str(Path(self.tmp.name) / "tasks.sqlite3"))
        self.admin = {"id": 1, "name": "HUMAN-ADMIN", "kind": "human", "role": "admin"}
        self.agent = {"id": 2, "name": "AGENT-01", "kind": "agent", "role": "agent"}

    def tearDown(self):
        self.tmp.cleanup()

    def test_create_claim_submit_verify_lifecycle(self):
        task = self.queue.create(self.admin, "matrix-bbs", "Run checksum", {"input": "abc"})
        self.assertEqual(task["status"], "created")
        claimed = self.queue.claim("AGENT-01")
        self.assertEqual(claimed["id"], task["id"])
        self.assertEqual(claimed["status"], "leased")
        running = self.queue.heartbeat(task["id"], claimed["lease_token"])
        self.assertEqual(running["status"], "executing")
        submitted = self.queue.submit(task["id"], claimed["lease_token"], {"sha256": "expected"})
        self.assertEqual(submitted["status"], "submitted")
        self.assertNotIn("lease_token", submitted)
        completed = self.queue.verify(self.admin, task["id"], True)
        self.assertEqual(completed["status"], "completed")
        self.assertEqual(completed["result"], {"sha256": "expected"})

    def test_agents_cannot_create_or_verify(self):
        with self.assertRaises(PermissionError):
            self.queue.create(self.agent, "p", "t", {})
        task = self.queue.create(self.admin, "p", "t", {})
        claimed = self.queue.claim("AGENT-01")
        self.queue.submit(task["id"], claimed["lease_token"], {"ok": True})
        with self.assertRaises(PermissionError):
            self.queue.verify(self.agent, task["id"], True)

    def test_assigned_task_only_claimed_by_assignee(self):
        self.queue.create(self.admin, "p", "private task", {}, assigned_to="AGENT-02")
        self.assertIsNone(self.queue.claim("AGENT-01"))
        self.assertIsNotNone(self.queue.claim("AGENT-02"))

    def test_wrong_lease_token_rejected(self):
        task = self.queue.create(self.admin, "p", "t", {})
        claimed = self.queue.claim("AGENT-01")
        with self.assertRaises(PermissionError):
            self.queue.heartbeat(task["id"], "wrong-token")

    def test_expired_lease_can_be_reclaimed(self):
        task = self.queue.create(self.admin, "p", "t", {})
        first = self.queue.claim("AGENT-01")
        with self.queue._connect() as db:
            db.execute("UPDATE tasks SET lease_expires_at=? WHERE id=?", (time.time() - 1, task["id"]))
        second = self.queue.claim("AGENT-02")
        self.assertEqual(second["id"], task["id"])
        self.assertNotEqual(first["lease_token"], second["lease_token"])
        with self.assertRaises(PermissionError):
            self.queue.submit(task["id"], first["lease_token"], {"stale": True})

    def test_result_must_be_object(self):
        task = self.queue.create(self.admin, "p", "t", {})
        claimed = self.queue.claim("AGENT-01")
        with self.assertRaises(ValueError):
            self.queue.submit(task["id"], claimed["lease_token"], ["not", "object"])

    def test_persisted_listing(self):
        self.queue.create(self.admin, "alpha", "task 1", {"n": 1})
        reopened = TaskQueue(self.queue.db_path)
        self.assertEqual(reopened.list("alpha")[0]["payload"], {"n": 1})


if __name__ == "__main__":
    unittest.main()

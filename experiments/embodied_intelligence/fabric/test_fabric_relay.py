import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("GITHUB_WORKFLOW_REF", "test/workflow@refs/heads/test")
os.environ.setdefault("GITHUB_RUN_ID", "1")
os.environ.setdefault("GITHUB_REPOSITORY", "pirateal/MatrixFlow")
os.environ.setdefault("MF_FABRIC_PATH", "test-session")

import fabric_relay as relay


class FakeWebSocket:
    def __init__(self, closed=False):
        self.closed = closed


class FabricRelayTests(unittest.TestCase):
    def setUp(self):
        for role in relay.ROLES:
            for tier in relay.TIERS:
                relay.CLIENTS[role][tier].clear()

    def test_primary_worker_preferred_then_standby_promoted(self):
        primary = {"ws": FakeWebSocket(), "ready": True, "tier": "primary",
                   "worker_id": "vision-p", "inflight": 0}
        standby = {"ws": FakeWebSocket(), "ready": True, "tier": "standby",
                   "worker_id": "vision-s", "inflight": 0}
        relay.CLIENTS["vision"]["primary"]["vision-p"] = primary
        relay.CLIENTS["vision"]["standby"]["vision-s"] = standby
        self.assertEqual(relay.live_workers("vision")[0]["worker_id"], "vision-p")
        relay.CLIENTS["vision"]["primary"].clear()
        self.assertEqual(relay.live_workers("vision")[0]["worker_id"], "vision-s")

    def test_unready_and_closed_workers_are_not_routed(self):
        relay.CLIENTS["spatial"]["primary"]["not-ready"] = {
            "ws": FakeWebSocket(), "ready": False, "tier": "primary",
            "worker_id": "not-ready", "inflight": 0,
        }
        relay.CLIENTS["spatial"]["standby"]["closed"] = {
            "ws": FakeWebSocket(closed=True), "ready": True, "tier": "standby",
            "worker_id": "closed", "inflight": 0,
        }
        self.assertEqual(relay.live_workers("spatial"), [])

    def test_sqlite_memory_and_feedback_context(self):
        with tempfile.TemporaryDirectory() as folder:
            with patch.object(relay, "DB_PATH", Path(folder) / "test.sqlite3"):
                relay.init_db()
                with relay.db() as con:
                    con.execute(
                        "INSERT INTO observations(session_id,frame_id,created,summary,object_count,objects_json) VALUES(?,?,?,?,?,?)",
                        ("s1", "1", 1.0, "Two objects visible", 2, "[]"),
                    )
                    con.execute(
                        "INSERT INTO feedback(session_id,frame_id,created,outcome,note,payload_json) VALUES(?,?,?,?,?,?)",
                        ("s1", "1", 2.0, "matched", "correct scene", "{}"),
                    )
                memory = relay.recent_memory("s1")
                self.assertEqual(memory["recent_observations"][0]["summary"], "Two objects visible")
                self.assertEqual(memory["feedback_counts"]["matched"], 1)

    def test_status_advertises_replica_tiers(self):
        status = relay.status_message()
        for role in relay.ROLES:
            self.assertIn("primary_ready", status["modules"][role])
            self.assertIn("standby_ready", status["modules"][role])


if __name__ == "__main__":
    unittest.main()

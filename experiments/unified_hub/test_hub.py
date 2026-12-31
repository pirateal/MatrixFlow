"""Contract tests for MatrixFlow Unified Operations Hub."""
import json
import os
import sys
import tempfile
import time
import threading
import unittest
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import HTTPError
from http.server import ThreadingHTTPServer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hub_server


class HubContractTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        hub_server.DB_PATH = Path(self.tmp.name) / "hub-test.sqlite3"
        hub_server.SESSION_PATH = "unit-test-session"
        hub_server.init_db()
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), hub_server.Handler)
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()
        self.base = f"http://127.0.0.1:{self.httpd.server_port}/unit-test-session"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=2)
        self.tmp.cleanup()

    def get(self, path):
        with urlopen(self.base + path, timeout=3) as r:
            return json.loads(r.read())

    def post(self, path, data):
        req = Request(self.base + path, data=json.dumps(data).encode(),
                      headers={"Content-Type": "application/json"})
        with urlopen(req, timeout=3) as r:
            return json.loads(r.read())

    def test_session_gate_and_status(self):
        with self.assertRaises(HTTPError):
            urlopen(f"http://127.0.0.1:{self.httpd.server_port}/api/status")
        status = self.get("/api/status")
        self.assertTrue(status["ok"])
        self.assertEqual(status["service"], "matrixflow-unified-hub")

    def test_shared_forum(self):
        created = self.post("/api/forum/threads", {
            "board_id": "engineering", "author": "Agent Architect",
            "title": "Integration proposal", "body": "Use one shared forum API."
        })
        detail = self.get("/api/forum/thread?id=" + created["thread_id"])
        self.assertEqual(detail["thread"]["author"], "Agent Architect")
        reply = self.post("/api/forum/replies", {
            "thread_id": created["thread_id"], "author": "Human operator",
            "body": "Please include tests."
        })
        self.assertTrue(reply["reply_id"])
        self.assertEqual(len(self.get("/api/forum/thread?id=" + created["thread_id"])["replies"]), 1)

    def test_agent_registration_and_task_lease(self):
        agent = self.post("/api/agents/register", {
            "name": "Verifier 01", "role": "reviewer", "program": "verifier",
            "capabilities": ["verification", "general"]
        })
        backup = self.post("/api/agents/register", {
            "name": "Verifier 02", "role": "reviewer", "program": "verifier",
            "capabilities": ["verification"]
        })
        self.post("/api/tasks", {
            "title": "Verify integration", "description": "Run the test suite.",
            "required_capability": "verification"
        })
        claimed = self.post("/api/tasks/claim", {
            "agent_id": agent["agent_id"], "capabilities": ["verification"]
        })
        self.assertIsNotNone(claimed["task"])
        self.assertEqual(self.post("/api/tasks/heartbeat", {
            "task_id": claimed["task"]["task_id"], "agent_id": agent["agent_id"]
        })["lease_seconds"], 90)
        with hub_server.connect() as db:
            db.execute("UPDATE tasks SET lease_until=? WHERE task_id=?",
                       (time.time()-1, claimed["task"]["task_id"]))
            db.commit()
        reclaimed = self.post("/api/tasks/claim", {
            "agent_id": backup["agent_id"], "capabilities": ["verification"]
        })
        self.assertEqual(reclaimed["task"]["claimed_by"], backup["agent_id"])
        with self.assertRaises(HTTPError):
            self.post("/api/tasks/result", {
                "task_id": claimed["task"]["task_id"], "agent_id": agent["agent_id"],
                "status": "completed", "result": "Stale lease must be rejected."
            })
        result = self.post("/api/tasks/result", {
            "task_id": claimed["task"]["task_id"], "agent_id": backup["agent_id"],
            "status": "completed", "result": "All checks passed."
        })
        self.assertEqual(result["status"], "completed")
        self.assertEqual(self.get("/api/tasks")["tasks"][0]["status"], "completed")

    def test_program_catalogue_and_tests(self):
        self.assertGreaterEqual(len(self.get("/api/programs")["programs"]), 6)
        result = self.get("/api/tests")
        names = {x["name"] for x in result["checks"]}
        self.assertIn("SQLite persistence", names)
        self.assertIn("Task queue schema", names)


if __name__ == "__main__":
    unittest.main(verbosity=2)

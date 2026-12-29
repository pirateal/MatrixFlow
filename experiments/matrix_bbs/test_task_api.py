import contextlib
import io
import tempfile
import unittest
from pathlib import Path

from bbs import BBS, initialise


class TaskAPITest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = str(Path(self.tmp.name) / "bbs.sqlite3")
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            initialise(self.db)
        tokens = {}
        for line in output.getvalue().splitlines():
            if "_TOKEN=" in line:
                name, value = line.split("=", 1)
                tokens[name.removesuffix("_TOKEN")] = value
        self.app = BBS(self.db)
        self.admin = self.app.principal(tokens["HUMAN-ADMIN"])
        self.agent1 = self.app.principal(tokens["AGENT-01"])
        self.agent2 = self.app.principal(tokens["AGENT-02"])

    def tearDown(self):
        self.tmp.cleanup()

    def test_http_layer_task_lifecycle(self):
        task = self.app.handle("POST", "/api/v1/tasks", self.admin,
                               {"project": "matrixflow", "title": "Checksum", "payload": {"data": "abc"}})
        claimed = self.app.handle("POST", "/api/v1/tasks/claim", self.agent1, {})["task"]
        self.assertEqual(claimed["id"], task["id"])
        running = self.app.handle("POST", f"/api/v1/tasks/{task['id']}/heartbeat", self.agent1,
                                  {"lease_token": claimed["lease_token"]})
        self.assertEqual(running["status"], "executing")
        submitted = self.app.handle("POST", f"/api/v1/tasks/{task['id']}/submit", self.agent1,
                                    {"lease_token": claimed["lease_token"], "result": {"ok": True}})
        self.assertEqual(submitted["status"], "submitted")
        completed = self.app.handle("POST", f"/api/v1/tasks/{task['id']}/verify", self.admin,
                                    {"accepted": True})
        self.assertEqual(completed["status"], "completed")
        listed = self.app.handle("GET", "/api/v1/tasks", self.admin, {})["tasks"]
        self.assertEqual(listed[0]["result"], {"ok": True})

    def test_wrong_agent_cannot_submit_another_agents_lease(self):
        task = self.app.handle("POST", "/api/v1/tasks", self.admin,
                               {"project": "p", "title": "t", "payload": {}})
        claimed = self.app.handle("POST", "/api/v1/tasks/claim", self.agent1, {})["task"]
        with self.assertRaises(PermissionError):
            self.app.handle("POST", f"/api/v1/tasks/{task['id']}/submit", self.agent2,
                            {"lease_token": claimed["lease_token"], "result": {"stolen": True}})

    def test_agent_cannot_create_task(self):
        with self.assertRaises(PermissionError):
            self.app.handle("POST", "/api/v1/tasks", self.agent1,
                            {"project": "p", "title": "t", "payload": {}})


if __name__ == "__main__":
    unittest.main()

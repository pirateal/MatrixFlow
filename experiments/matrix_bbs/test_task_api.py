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

    def test_agents_cannot_list_all_tasks(self):
        with self.assertRaises(PermissionError):
            self.app.handle("GET", "/api/v1/tasks", self.agent1, {})

    def test_worker_can_read_only_its_assigned_task(self):
        task1 = self.app.handle("POST", "/api/v1/tasks", self.admin,
                                {"project": "p", "title": "for agent one", "payload": {},
                                 "assigned_to": "AGENT-01"})
        task2 = self.app.handle("POST", "/api/v1/tasks", self.admin,
                                {"project": "p", "title": "for agent two", "payload": {},
                                 "assigned_to": "AGENT-02"})
        self.assertEqual(self.app.handle("GET", f"/api/v1/tasks/{task1['id']}", self.agent1, {})["id"],
                         task1["id"])
        with self.assertRaises(PermissionError):
            self.app.handle("GET", f"/api/v1/tasks/{task2['id']}", self.agent1, {})

    def test_wrong_agent_cannot_submit_another_agents_lease(self):
        task = self.app.handle("POST", "/api/v1/tasks", self.admin,
                               {"project": "p", "title": "t", "payload": {}})
        claimed = self.app.handle("POST", "/api/v1/tasks/claim", self.agent1, {})["task"]
        with self.assertRaises(PermissionError):
            self.app.handle("POST", f"/api/v1/tasks/{task['id']}/submit", self.agent2,
                            {"lease_token": claimed["lease_token"], "result": {"stolen": True}})

    def test_worker_registration_and_cache_aware_selection(self):
        profile = {
            "name": "AGENT-01", "architecture": "x86_64", "vendor": "AMD",
            "cpu_model": "Test CPU", "llc_bytes": 512 * 1024**2,
            "memory_bytes": 64 * 1024**3, "physical_cores": 32,
            "benchmark_score": 123.4, "max_jobs": 2,
            "capabilities": {"matrixflow_fp4": True}
        }
        registered = self.app.handle("POST", "/api/v1/workers/register", self.agent1, profile)
        self.assertEqual(registered["state"], "standby")
        selected = self.app.handle("POST", "/api/v1/workers/select", self.admin,
                                   {"architecture": "amd64", "min_llc_bytes": 256 * 1024**2})
        self.assertEqual(selected["worker"]["name"], "AGENT-01")
        with self.assertRaises(PermissionError):
            self.app.handle("GET", "/api/v1/workers", self.agent1, {})

    def test_worker_reservation_renewal_and_release(self):
        profile = {
            "name": "AGENT-01", "architecture": "x86_64", "llc_bytes": 256 * 1024**2,
            "memory_bytes": 32 * 1024**3, "physical_cores": 16, "max_jobs": 1,
            "capabilities": {"matrixflow_fp4": True}
        }
        self.app.handle("POST", "/api/v1/workers/register", self.agent1, profile)
        lease = self.app.handle("POST", "/api/v1/workers/reserve", self.admin,
                                {"worker_name": "AGENT-01", "job_id": "render-001"})
        self.assertEqual(self.app.workers.get("AGENT-01")["active_jobs"], 1)
        with self.assertRaises(RuntimeError):
            self.app.handle("POST", "/api/v1/workers/reserve", self.admin,
                            {"worker_name": "AGENT-01", "job_id": "render-002"})
        renewed = self.app.handle("POST", f"/api/v1/workers/leases/{lease['lease_id']}/renew",
                                  self.agent1, {"lease_token": lease["lease_token"]})
        self.assertGreater(renewed["expires_at"], lease["expires_at"])
        with self.assertRaises(PermissionError):
            self.app.handle("POST", f"/api/v1/workers/leases/{lease['lease_id']}/release",
                            self.agent2, {"lease_token": lease["lease_token"]})
        released = self.app.handle("POST", f"/api/v1/workers/leases/{lease['lease_id']}/release",
                                   self.agent1, {"lease_token": lease["lease_token"]})
        self.assertEqual(released["status"], "released")
        self.assertEqual(self.app.workers.get("AGENT-01")["active_jobs"], 0)

    def test_one_call_dispatch_atomically_selects_and_reserves_worker(self):
        profile = {
            "name": "AGENT-01", "architecture": "x86_64", "vendor": "AMD",
            "llc_bytes": 768 * 1024**2, "memory_bytes": 64 * 1024**3,
            "physical_cores": 32, "benchmark_score": 80, "max_jobs": 1,
            "capabilities": {"matrixflow_fp4": True}
        }
        self.app.handle("POST", "/api/v1/workers/register", self.agent1, profile)
        response = self.app.handle("POST", "/api/v1/workers/dispatch", self.admin,
                                   {"job_id": "fp4-cache-bench", "architecture": "amd64",
                                    "min_llc_bytes": 512 * 1024**2,
                                    "required_capabilities": ["matrixflow_fp4"]})
        lease = response["lease"]
        self.assertEqual(lease["worker_name"], "AGENT-01")
        self.assertEqual(self.app.workers.get("AGENT-01")["active_jobs"], 1)

    def test_admin_can_release_reserved_worker_capacity_after_verification(self):
        profile = {
            "name": "AGENT-01", "architecture": "x86_64", "llc_bytes": 512 * 1024**2,
            "memory_bytes": 32 * 1024**3, "physical_cores": 16, "max_jobs": 1,
            "capabilities": {"task_sha256": True, "task_sum_i64": True},
        }
        self.app.handle("POST", "/api/v1/workers/register", self.agent1, profile)
        lease = self.app.handle("POST", "/api/v1/workers/dispatch", self.admin,
                                {"job_id": "verified-task-1",
                                 "required_capabilities": ["task_sha256"]})["lease"]
        self.assertEqual(self.app.workers.get("AGENT-01")["active_jobs"], 1)
        released = self.app.handle(
            "POST", f"/api/v1/workers/leases/{lease['lease_id']}/release",
            self.admin, {"lease_token": lease["lease_token"]},
        )
        self.assertEqual(released["status"], "released")
        self.assertEqual(self.app.workers.get("AGENT-01")["active_jobs"], 0)

    def test_agent_cannot_create_task(self):
        with self.assertRaises(PermissionError):
            self.app.handle("POST", "/api/v1/tasks", self.agent1,
                            {"project": "p", "title": "t", "payload": {}})


if __name__ == "__main__":
    unittest.main()

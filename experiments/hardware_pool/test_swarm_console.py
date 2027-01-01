import json
import threading
import unittest
from http.server import ThreadingHTTPServer
from urllib.request import urlopen, Request
from urllib.error import HTTPError
from tempfile import TemporaryDirectory
from unittest.mock import patch
from pathlib import Path

from pool_manager import HardwarePool
from worker import WorkerRuntime
from swarm_console import public_snapshot, make_handler
import swarm_console
from swarm_bootstrap import extract_quick_tunnel_url


class SwarmConsoleTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.pool = HardwarePool(Path(self.tmp.name) / "pool.sqlite3")
        runtime = WorkerRuntime("console-test-worker")
        self.pool.register(runtime.worker_id, runtime.inventory, runtime.capabilities)

    def tearDown(self):
        self.tmp.cleanup()

    def test_public_snapshot_is_sanitized_and_reports_real_inventory(self):
        data = public_snapshot(self.pool)
        self.assertEqual(data["pool"]["active_online"], 1)
        self.assertEqual(data["workers"][0]["worker_id"], "console-test-worker")
        inventory = data["workers"][0]["inventory"]
        self.assertIn("logical_cpus", inventory["cpu"])
        self.assertNotIn("flags", inventory["cpu"])
        self.assertNotIn("network_interfaces", inventory)
        self.assertEqual(data["services"], [])
        self.assertEqual(data["models"], [])

    def test_http_status_endpoint_is_read_only(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(self.pool))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{server.server_port}"
        try:
            for route in ("/", "/index.html", "/servers", "/servers/", "/?source=phone"):
                with urlopen(base + route, timeout=3) as response:
                    page = response.read().decode()
                    self.assertEqual(response.status, 200)
                    self.assertIn("MATRIXFLOW / SWARM DECK", page)
            for route in ("/api/v1/status", "/api/v1/status?refresh=1", "/api/v1/health/"):
                with urlopen(base + route, timeout=3) as response:
                    payload = json.loads(response.read())
                    self.assertEqual(response.status, 200)
                    if isinstance(payload.get("workers"), list):
                        self.assertEqual(payload["workers"][0]["worker_id"], "console-test-worker")
                    if route.startswith("/api/v1/health"):
                        self.assertIn("control_plane_ready", payload)
                        self.assertIn("ready", payload)
            request = Request(base + "/api/v1/status", data=b"{}", method="POST")
            with self.assertRaises(HTTPError) as caught:
                urlopen(request, timeout=3)
            self.assertEqual(caught.exception.code, 405)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_quick_tunnel_url_parser_matches_cloudflared_banner(self):
        banner = """
        INF |  Your quick Tunnel has been created! Visit it at (it may take some time to be reachable):
        INF |  https://develops-plaintiff-breach-advertisers.trycloudflare.com
        """
        self.assertEqual(
            extract_quick_tunnel_url(banner),
            "https://develops-plaintiff-breach-advertisers.trycloudflare.com",
        )

    def test_health_endpoint_distinguishes_liveness_from_swarm_readiness(self):
        original = dict(swarm_console.SERVICE_STATE)
        server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(self.pool))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{server.server_port}/api/v1/health"
        try:
            swarm_console.update_service_state(
                phase="http_ready", http_ready=True, relay_ready=False,
                rendezvous_ready=False, workers_ready=False,
                tasks_verified=False, boot_ready=False, last_error=None,
            )
            with urlopen(base, timeout=3) as response:
                health = json.loads(response.read())
            self.assertTrue(health["ok"])
            self.assertFalse(health["control_plane_ready"])
            self.assertFalse(health["ready"])

            swarm_console.update_service_state(
                phase="rendezvous_ready", relay_ready=True, rendezvous_ready=True,
            )
            with urlopen(base, timeout=3) as response:
                health = json.loads(response.read())
            self.assertTrue(health["control_plane_ready"])
            self.assertFalse(health["ready"])

            swarm_console.update_service_state(
                phase="ready", workers_ready=True, tasks_verified=True, boot_ready=True,
            )
            with urlopen(base, timeout=3) as response:
                health = json.loads(response.read())
            self.assertTrue(health["ready"])
            self.assertTrue(health["checks"]["worker_fabric"])
            self.assertTrue(health["checks"]["startup_tasks"])
        finally:
            with swarm_console.SERVICE_STATE_LOCK:
                swarm_console.SERVICE_STATE.clear()
                swarm_console.SERVICE_STATE.update(original)
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_operator_task_api_requires_bearer_and_accepts_bounded_fp4_work(self):
        original = dict(swarm_console.SERVICE_STATE)
        token = "operator-test-token-" + ("x" * 48)
        server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(self.pool))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        with patch.dict("os.environ", {"SWARM_OPERATOR_TOKEN": token}):
            thread.start()
            base = f"http://127.0.0.1:{server.server_port}"
            try:
                request = Request(base + "/api/v1/tasks", data=b'{"capability":"fp4.vector_add","payload":{"a":[1],"b":[2]}}', method="POST", headers={"Content-Type":"application/json"})
                with self.assertRaises(HTTPError) as caught:
                    urlopen(request, timeout=3)
                self.assertEqual(caught.exception.code, 401)

                body = json.dumps({"capability":"fp4.vector_add","payload":{"a":[1,15],"b":[2,1]}}).encode()
                request = Request(base + "/api/v1/tasks", data=body, method="POST",
                                  headers={"Content-Type":"application/json","Authorization":"Bearer "+token})
                with urlopen(request, timeout=3) as response:
                    accepted = json.loads(response.read())
                    self.assertEqual(response.status, 202)
                    self.assertTrue(accepted["accepted"])
                    task_id = accepted["task"]["task_id"]
                    self.assertEqual(accepted["task"]["status"], "queued")

                # Exercise the same SQLite lease/worker/complete path used by the MuxTunnel adapter.
                lease = self.pool.claim("console-test-worker")
                self.assertIsNotNone(lease)
                runtime = WorkerRuntime("console-test-worker")
                result = runtime.execute({"protocol_version":1,"task_id":task_id,
                                          "capability":lease["capability"],"payload":lease["payload"]})
                self.assertEqual(result["status"], "success")
                completed = self.pool.complete("console-test-worker", task_id, lease["lease_token"], result)
                self.assertEqual(completed["status"], "completed")

                request = Request(base + "/api/v1/tasks?limit=10", headers={"Authorization":"Bearer "+token})
                with urlopen(request, timeout=3) as response:
                    listed = json.loads(response.read())
                self.assertEqual(listed["count"], 1)
                self.assertEqual(listed["tasks"][0]["task_id"], task_id)
                self.assertEqual(listed["tasks"][0]["status"], "completed")

                request = Request(base + "/api/v1/tasks/" + task_id, headers={"Authorization":"Bearer "+token})
                with urlopen(request, timeout=3) as response:
                    detail = json.loads(response.read())
                self.assertEqual(detail["task"]["capability"], "fp4.vector_add")
                self.assertEqual(detail["task"]["result"]["output"]["values"], [3, 0])

                bad = json.dumps({"capability":"shell.exec","payload":{"command":"id"}}).encode()
                request = Request(base + "/api/v1/tasks", data=bad, method="POST",
                                  headers={"Content-Type":"application/json","Authorization":"Bearer "+token})
                with self.assertRaises(HTTPError) as caught:
                    urlopen(request, timeout=3)
                self.assertEqual(caught.exception.code, 400)
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=2)
                with swarm_console.SERVICE_STATE_LOCK:
                    swarm_console.SERVICE_STATE.clear()
                    swarm_console.SERVICE_STATE.update(original)

    def test_operator_task_api_is_disabled_without_a_long_operator_secret(self):
        with patch.dict("os.environ", {"SWARM_OPERATOR_TOKEN": ""}):
            server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(self.pool))
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                request = Request(f"http://127.0.0.1:{server.server_port}/api/v1/tasks")
                with self.assertRaises(HTTPError) as caught:
                    urlopen(request, timeout=3)
                self.assertEqual(caught.exception.code, 503)
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=2)

    def test_v3_dashboard_sections_and_local_only_simulation_are_present(self):
        page_path = Path(__file__).resolve().parents[2] / "docs" / "swarm" / "index.html"
        page = page_path.read_text(encoding="utf-8")
        for section in ("observatory", "research", "architecture", "circuit", "cache", "distributed", "ai", "code", "academy", "roadmap", "community"):
            self.assertIn('id="' + section + '"', page)
        self.assertIn("SIMULATION ONLY", page)
        self.assertIn("connect-src", page)
        self.assertIn("allow-scripts", page)
        self.assertIn("api/v1/status", page)
        self.assertIn('id="tasks"', page)
        self.assertIn('id="workspace"', page)
        self.assertIn("External API", page)
        workflow_path = Path(__file__).resolve().parents[2] / ".github" / "workflows" / "matrixflow-mobile-swarm-console.yml"
        workflow = workflow_path.read_text(encoding="utf-8")
        self.assertIn('RUNNER_USER="alex"', workflow)
        self.assertIn('x11vnc -display :1 -listen 127.0.0.1 -rfbport 5900 -forever -shared -nopw', workflow)
        self.assertIn('websockify --web="$NOVNC_WEB_ROOT"', workflow)
        self.assertIn('url=/vnc.html?autoconnect=true&resize=remote&path=websockify', workflow)
        self.assertIn('http://127.0.0.1:6081/vnc.html?autoconnect=true&resize=remote&path=websockify', workflow)
        self.assertNotIn('BasicHTTPAuth', workflow)
        self.assertNotIn('--auth-source="matrixflow:$OPERATOR_TOKEN"', workflow)

if __name__ == "__main__":
    unittest.main()

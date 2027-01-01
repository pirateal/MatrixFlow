import json
import threading
import unittest
from http.server import ThreadingHTTPServer
from urllib.request import urlopen, Request
from urllib.error import HTTPError
from tempfile import TemporaryDirectory
from pathlib import Path

from pool_manager import HardwarePool
from worker import WorkerRuntime
from swarm_console import public_snapshot, make_handler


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
                    if "workers" in payload:
                        self.assertEqual(payload["workers"][0]["worker_id"], "console-test-worker")
            request = Request(base + "/api/v1/status", data=b"{}", method="POST")
            with self.assertRaises(HTTPError) as caught:
                urlopen(request, timeout=3)
            self.assertEqual(caught.exception.code, 405)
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

if __name__ == "__main__":
    unittest.main()

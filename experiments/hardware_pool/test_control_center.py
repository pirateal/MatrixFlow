import json
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from pathlib import Path

from control_center import make_handler, resource_document
from pool_manager import HardwarePool


class ControlCenterTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.db = str(Path(self.temp.name) / "pool.sqlite3")
        self.pool = HardwarePool(self.db)
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(self.pool, "test-secret"))
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base = f"http://127.0.0.1:{self.server.server_port}"

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)
        self.temp.cleanup()

    def get(self, path, token="test-secret"):
        headers = {"Authorization": "Bearer " + token} if token else {}
        return urlopen(Request(self.base + path, headers=headers), timeout=3)

    def test_api_requires_bearer_token(self):
        with self.assertRaises(HTTPError) as caught:
            self.get("/api/v1/resources", token=None)
        self.assertEqual(caught.exception.code, 401)

    def test_resources_endpoint_returns_empty_pool_snapshot(self):
        response = self.get("/api/v1/resources")
        data = json.loads(response.read())
        self.assertEqual(response.status, 200)
        self.assertEqual(data["resources"]["workers"]["online"], 0)
        self.assertEqual(data["resources"]["online_capacity"]["logical_cpus"], 0)
        self.assertEqual(data["pool"]["active_capacity"], 4)

    def test_dashboard_is_served(self):
        response = self.get("/")
        self.assertIn(b"MatrixFlow Control Center", response.read())

    def test_mutation_methods_are_disabled(self):
        request = Request(self.base + "/api/v1/resources",
                          data=b"{}", method="POST",
                          headers={"Authorization": "Bearer test-secret"})
        with self.assertRaises(HTTPError) as caught:
            urlopen(request, timeout=3)
        self.assertEqual(caught.exception.code, 405)

    def test_resource_document_does_not_call_mutating_snapshot(self):
        def forbidden_snapshot(*args, **kwargs):
            raise AssertionError("dashboard must not invoke mutating pool.snapshot()")
        self.pool.snapshot = forbidden_snapshot
        data = resource_document(self.pool)
        self.assertEqual(data["resources"]["workers"]["online"], 0)
    def test_resource_document_contains_distributed_memory_boundary(self):
        data = resource_document(self.pool)
        self.assertEqual(data["resources"]["resource_model"], "distributed_per_worker")
        self.assertTrue(any("not a coherent shared address space" in x
                            for x in data["resources"]["accounting_notes"]))


if __name__ == "__main__":
    unittest.main()

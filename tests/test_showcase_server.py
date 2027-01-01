import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

MODULE = Path(__file__).resolve().parents[1] / "experiments" / "showcase" / "server.py"
SPEC = importlib.util.spec_from_file_location("matrixflow_showcase_server", MODULE)
server = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(server)


class ShowcaseStatusTests(unittest.TestCase):
    def setUp(self):
        self.previous = server.STATUS_FILE

    def tearDown(self):
        server.STATUS_FILE = self.previous

    def test_unconfigured_status_is_explicitly_disconnected(self):
        server.STATUS_FILE = None
        result = server.read_status()
        self.assertFalse(result["connected"])
        self.assertEqual(result["workers"], [])

    def test_status_file_is_sanitized_and_read_only(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "status.json"
            path.write_text(json.dumps({
                "workers": [
                    {"id": "worker-a", "architecture": "x86_64", "state": "ready",
                     "cpu_percent": 42.5, "secret": "must-not-leak"},
                    {"id": "worker-b", "architecture": "aarch64", "state": "busy",
                     "cpu_percent": "unknown"},
                ],
                "ai_runtime": {"summary": "2 CPU models"},
                "credentials": {"token": "must-not-leak"},
            }), encoding="utf-8")
            server.STATUS_FILE = str(path)
            result = server.read_status()
        self.assertTrue(result["connected"])
        self.assertEqual(len(result["workers"]), 2)
        self.assertEqual(result["workers"][0]["cpu_percent"], 42.5)
        self.assertIsNone(result["workers"][1]["cpu_percent"])
        self.assertNotIn("secret", json.dumps(result))
        self.assertNotIn("credentials", result)

    def test_missing_or_invalid_file_fails_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.json"
            path.write_text("{broken", encoding="utf-8")
            server.STATUS_FILE = str(path)
            result = server.read_status()
        self.assertFalse(result["connected"])
        self.assertEqual(result["workers"], [])


if __name__ == "__main__":
    unittest.main()

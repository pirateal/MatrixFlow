import json
import subprocess
import sys
import time
import unittest
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class BrowserLiteSmokeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.proc = subprocess.Popen(
            [sys.executable, str(ROOT / "server.py")],
            cwd=ROOT,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        for _ in range(50):
            try:
                urllib.request.urlopen("http://127.0.0.1:8080/health", timeout=0.2)
                break
            except Exception:
                time.sleep(0.1)
        else:
            raise RuntimeError("Browser Lite server did not start")

    @classmethod
    def tearDownClass(cls):
        cls.proc.terminate()
        try:
            cls.proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            cls.proc.kill()
            cls.proc.wait(timeout=3)

    def test_health_endpoint(self):
        with urllib.request.urlopen("http://127.0.0.1:8080/health") as response:
            payload = json.loads(response.read())
        self.assertEqual(payload["status"], "ok")
        self.assertEqual(payload["service"], "matrixflow-browser-lite")

    def test_ping_endpoint(self):
        with urllib.request.urlopen("http://127.0.0.1:8080/api/ping") as response:
            payload = json.loads(response.read())
        self.assertEqual(payload["status"], "ok")
        self.assertGreater(payload["server_time_ns"], 0)

    def test_dashboard_served(self):
        with urllib.request.urlopen("http://127.0.0.1:8080/") as response:
            body = response.read().decode("utf-8")
        self.assertIn("MatrixFlow Browser Lite", body)


if __name__ == "__main__":
    unittest.main()

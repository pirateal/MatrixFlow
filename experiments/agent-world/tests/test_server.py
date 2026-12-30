import json
import subprocess
import sys
import time
import unittest
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class AgentWorldServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.proc = subprocess.Popen(
            [sys.executable, str(ROOT / "server.py")],
            cwd=ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        for _ in range(50):
            try:
                urllib.request.urlopen("http://127.0.0.1:8765/api/health", timeout=1)
                break
            except Exception:
                time.sleep(0.1)
        else:
            raise RuntimeError("agent world server did not start")

    @classmethod
    def tearDownClass(cls):
        cls.proc.terminate()
        try:
            cls.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            cls.proc.kill()

    def get_json(self, path):
        with urllib.request.urlopen("http://127.0.0.1:8765" + path, timeout=3) as response:
            self.assertEqual(response.status, 200)
            return json.loads(response.read())

    def test_health_declares_demo_mode(self):
        data = self.get_json("/api/health")
        self.assertEqual(data["status"], "ok")
        self.assertEqual(data["mode"], "demo")

    def test_state_has_five_unique_agents_and_tasks(self):
        data = self.get_json("/api/state")
        self.assertEqual(data["mode"], "demo")
        self.assertEqual(data["live_agents"], 0)
        self.assertEqual(len(data["agents"]), 5)
        self.assertEqual(len({a["id"] for a in data["agents"]}), 5)
        self.assertEqual(len(data["tasks"]), 5)
        self.assertIn("World Director", [a["name"] for a in data["agents"]])

    def test_viewer_is_served(self):
        with urllib.request.urlopen("http://127.0.0.1:8765/", timeout=3) as response:
            html = response.read().decode()
        self.assertIn("MatrixFlow", html)
        self.assertIn("three.module.js", html)
        self.assertIn("DEMO MODE", html)


if __name__ == "__main__":
    unittest.main()

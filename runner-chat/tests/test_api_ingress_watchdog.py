#!/usr/bin/env python3
"""Tests for the MatrixFlow public API ingress watchdog."""
import json
import tempfile
import unittest
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from api_ingress_watchdog import endpoint_from_line, probe_public_api, write_state


class Response:
    status = 200
    def __init__(self, payload):
        self.payload = json.dumps(payload).encode()
    def __enter__(self):
        return self
    def __exit__(self, *args):
        return False
    def read(self):
        return self.payload


class ApiIngressWatchdogTests(unittest.TestCase):
    def test_endpoint_parser(self):
        self.assertEqual(endpoint_from_line("Quick Tunnel: https://raw-curtis.trycloudflare.com"),
                         "https://raw-curtis.trycloudflare.com")
        self.assertIsNone(endpoint_from_line("no URL"))
        self.assertIsNone(endpoint_from_line("https://not-cloudflare.example"))

    def test_public_probe(self):
        calls = []
        def opener(request, timeout=5):
            calls.append(request.full_url)
            if request.full_url.endswith("/health"):
                return Response({"ok": True, "loaded": True})
            return Response({"data": [{"id": str(i)} for i in range(9)]})
        result = probe_public_api("https://example.trycloudflare.com", opener=opener)
        self.assertEqual(result, {"health": "pass", "models": 9})
        self.assertEqual(calls, [
            "https://example.trycloudflare.com/health",
            "https://example.trycloudflare.com/v1/models",
        ])

    def test_probe_rejects_bad_health_and_catalogue(self):
        def bad_health(request, timeout=5):
            return Response({"ok": False})
        with self.assertRaisesRegex(RuntimeError, "health"):
            probe_public_api("https://example.trycloudflare.com", opener=bad_health)

        def bad_catalogue(request, timeout=5):
            return Response({"ok": True} if request.full_url.endswith("/health") else {"data": []})
        with self.assertRaisesRegex(RuntimeError, "nine-model"):
            probe_public_api("https://example.trycloudflare.com", opener=bad_catalogue)

    def test_state_publication(self):
        with tempfile.TemporaryDirectory() as d:
            state = Path(d) / "state.json"
            write_state(state, generation=2, status="ready", url="https://example.trycloudflare.com")
            payload = json.loads(state.read_text())
            self.assertEqual(payload["generation"], 2)
            self.assertEqual(payload["status"], "ready")
            self.assertEqual(payload["url"], "https://example.trycloudflare.com")


if __name__ == "__main__":
    unittest.main(verbosity=2)

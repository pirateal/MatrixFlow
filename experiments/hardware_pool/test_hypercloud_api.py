#!/usr/bin/env python3
"""Tests for the authenticated HyperCloud external API."""
import json
import os
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

from hypercloud_api import Gateway, make_handler


class HyperCloudApiTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.token = "test-token-" + ("x" * 40)
        self.gateway = Gateway(os.path.join(self.temp.name, "pool.sqlite3"), self.token)
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(self.gateway))
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base = "http://127.0.0.1:%d" % self.server.server_address[1]

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)
        self.temp.cleanup()

    def request(self, path, method="GET", body=None, token=None):
        raw = None if body is None else json.dumps(body).encode()
        headers = {}
        if raw is not None:
            headers["Content-Type"] = "application/json"
        if token is not None:
            headers["Authorization"] = "Bearer " + token
        req = urllib.request.Request(self.base + path, data=raw, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=3) as response:
                return response.status, json.loads(response.read())
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read())

    def test_health_is_minimal_and_public(self):
        status, data = self.request("/health")
        self.assertEqual(status, 200)
        self.assertEqual(data["status"], "ok")
        self.assertNotIn("workers", data)

    def test_private_resources_require_bearer_token(self):
        self.assertEqual(self.request("/v1/resources")[0], 401)
        self.assertEqual(self.request("/v1/resources", token="wrong-token")[0], 401)
        status, data = self.request("/v1/resources", token=self.token)
        self.assertEqual(status, 200)
        self.assertEqual(data["workers"], [])

    def test_task_submission_and_polling(self):
        body = {"capability": "fp4.vector_add", "payload": {"a": [1, 2], "b": [3, 4]}}
        self.assertEqual(self.request("/v1/tasks", "POST", body)[0], 401)
        status, data = self.request("/v1/tasks", "POST", body, self.token)
        self.assertEqual(status, 202)
        self.assertEqual(data["status"], "queued")
        task_status, task = self.request(data["poll"], token=self.token)
        self.assertEqual(task_status, 200)
        self.assertEqual(task["payload"], body["payload"])

    def test_arbitrary_shell_capability_is_rejected(self):
        status, data = self.request("/v1/tasks", "POST",
                                    {"capability": "shell.exec", "payload": {"cmd": "id"}},
                                    self.token)
        self.assertEqual(status, 400)
        self.assertEqual(data["error"], "invalid_request")

    def test_resource_requirements_are_allowlisted(self):
        status, _ = self.request("/v1/tasks", "POST",
            {"capability": "system.inspect", "requirements": {"host": "127.0.0.1"}},
            self.token)
        self.assertEqual(status, 400)
        status, _ = self.request("/v1/tasks", "POST",
            {"capability": "system.inspect", "requirements": {"architecture": "x86_64"}},
            self.token)
        self.assertEqual(status, 202)

    def test_invalid_architecture_and_retry_count_are_rejected(self):
        status, _ = self.request("/v1/tasks", "POST",
            {"capability": "system.inspect", "requirements": {"architecture": "windows"}},
            self.token)
        self.assertEqual(status, 400)
        status, _ = self.request("/v1/tasks", "POST",
            {"capability": "system.inspect", "max_attempts": 99},
            self.token)
        self.assertEqual(status, 400)

    def test_unknown_task_returns_404(self):
        status, data = self.request("/v1/tasks/not-a-task", token=self.token)
        self.assertEqual(status, 404)
        self.assertEqual(data["error"], "task_not_found")


if __name__ == "__main__":
    unittest.main()

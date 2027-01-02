from __future__ import annotations

import hashlib
import json
import os
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import HTTPError

import ai_gateway


class GatewayTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        ai_gateway.DB_PATH = root / "gateway.sqlite3"
        ai_gateway.IDENTITIES_PATH = root / "identities.json"
        token = "test-token-" + ("x" * 40)
        ai_gateway.IDENTITIES_PATH.write_text(json.dumps({
            "test-ai": {"token_sha256": hashlib.sha256(token.encode()).hexdigest(),
                        "scopes": ["status:read", "tasks:submit", "tasks:read"], "enabled": True},
            "read-only-ai": {"token_sha256": hashlib.sha256(("read-" + "y" * 40).encode()).hexdigest(),
                             "scopes": ["status:read", "tasks:read"], "enabled": True}
        }))
        self.token = token
        ai_gateway.initialize_db()
        self.http = ThreadingHTTPServer(("127.0.0.1", 0), ai_gateway.Handler)
        self.thread = threading.Thread(target=self.http.serve_forever, daemon=True)
        self.thread.start()
        self.base = "http://127.0.0.1:%d" % self.http.server_port

    def tearDown(self):
        self.http.shutdown()
        self.http.server_close()
        self.thread.join(timeout=2)
        self.tmp.cleanup()

    def request(self, path, token=None, body=None):
        headers = {}
        if token:
            headers["Authorization"] = "Bearer " + token
        data = json.dumps(body).encode() if body is not None else None
        if data is not None:
            headers["Content-Type"] = "application/json"
        req = Request(self.base + path, data=data, headers=headers)
        try:
            with urlopen(req) as response:
                return response.status, json.loads(response.read())
        except HTTPError as exc:
            return exc.code, json.loads(exc.read())

    def test_health_is_public_but_status_requires_auth(self):
        self.assertEqual(self.request("/healthz")[0], 200)
        self.assertEqual(self.request("/v1/status")[0], 401)
        self.assertEqual(self.request("/v1/status", self.token)[0], 200)

    def test_scope_enforced(self):
        self.assertEqual(self.request("/v1/tasks", "read-" + "y" * 40,
                                      {"task_type":"matrixflow.health_check",
                                       "architecture":"x86_64","payload":{}})[0], 403)

    def test_task_queue_and_identity_isolation(self):
        status, accepted = self.request("/v1/tasks", self.token, {
            "task_type":"matrixflow.health_check","architecture":"x86_64","payload":{}})
        self.assertEqual(status, 202)
        self.assertEqual(accepted["state"], "queued")
        self.assertEqual(self.request("/v1/tasks/" + accepted["task_id"], self.token)[0], 200)
        self.assertEqual(self.request("/v1/tasks/" + accepted["task_id"],
                                      "read-" + "y" * 40)[0], 404)

    def test_arbitrary_command_or_task_is_rejected(self):
        status, result = self.request("/v1/tasks", self.token, {
            "task_type":"shell.exec","architecture":"x86_64","payload":{"command":"id"}})
        self.assertEqual(status, 400)
        self.assertEqual(result["error"], "task_type_not_allowed")

    def test_disabled_identity_is_rejected(self):
        data = json.loads(ai_gateway.IDENTITIES_PATH.read_text())
        data["test-ai"]["enabled"] = False
        ai_gateway.IDENTITIES_PATH.write_text(json.dumps(data))
        self.assertEqual(self.request("/v1/status", self.token)[0], 401)


if __name__ == "__main__":
    unittest.main()

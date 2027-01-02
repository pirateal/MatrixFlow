#!/usr/bin/env python3
"""HTTP-level tests for the MatrixFlow HyperCloud MCP adapter."""
import json
import os
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

from hypercloud_mcp import make_handler
from hypercloud_api import Gateway


class MCPTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.api_token = "api-" + "a" * 48
        self.mcp_token = "mcp-" + "b" * 48
        self.gateway = Gateway(os.path.join(self.temp.name, "pool.sqlite3"), self.api_token)
        self.server = ThreadingHTTPServer(
            ("127.0.0.1", 0), make_handler(self.gateway, self.mcp_token, set())
        )
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.url = "http://127.0.0.1:%d/mcp" % self.server.server_address[1]

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)
        self.temp.cleanup()

    def post(self, message, token=None, origin=None):
        headers = {"Content-Type": "application/json",
                   "Accept": "application/json, text/event-stream"}
        if token is not None:
            headers["Authorization"] = "Bearer " + token
        if origin:
            headers["Origin"] = origin
        request = urllib.request.Request(
            self.url, data=json.dumps(message).encode(), headers=headers, method="POST"
        )
        try:
            with urllib.request.urlopen(request, timeout=3) as response:
                raw = response.read()
                return response.status, json.loads(raw) if raw else None
        except urllib.error.HTTPError as exc:
            raw = exc.read()
            return exc.code, json.loads(raw) if raw else None

    def test_authentication_required(self):
        status, _ = self.post({"jsonrpc": "2.0", "id": 1, "method": "initialize"})
        self.assertEqual(status, 401)

    def test_initialize_and_tools_list(self):
        status, data = self.post({
            "jsonrpc": "2.0", "id": 1, "method": "initialize",
            "params": {"protocolVersion": "2025-03-26",
                       "capabilities": {}, "clientInfo": {"name": "test", "version": "1"}}
        }, self.mcp_token)
        self.assertEqual(status, 200)
        self.assertEqual(data["result"]["protocolVersion"], "2025-03-26")
        status, data = self.post({"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
                                 self.mcp_token)
        self.assertEqual(status, 200)
        self.assertEqual({x["name"] for x in data["result"]["tools"]},
                         {"matrixflow_list_workers", "matrixflow_submit_task", "matrixflow_get_task"})

    def test_submit_and_poll_task_through_mcp(self):
        status, data = self.post({
            "jsonrpc": "2.0", "id": 3, "method": "tools/call",
            "params": {"name": "matrixflow_submit_task", "arguments": {
                "capability": "fp4.vector_add", "payload": {"a": [1, 2], "b": [3, 4]}}}
        }, self.mcp_token)
        self.assertEqual(status, 200)
        self.assertFalse(data["result"]["isError"])
        task_id = data["result"]["structuredContent"]["task_id"]
        status, data = self.post({
            "jsonrpc": "2.0", "id": 4, "method": "tools/call",
            "params": {"name": "matrixflow_get_task", "arguments": {"task_id": task_id}}
        }, self.mcp_token)
        self.assertEqual(status, 200)
        self.assertEqual(data["result"]["structuredContent"]["task_id"], task_id)

    def test_unknown_tool_rejected(self):
        status, data = self.post({
            "jsonrpc": "2.0", "id": 5, "method": "tools/call",
            "params": {"name": "shell_exec", "arguments": {"command": "id"}}
        }, self.mcp_token)
        self.assertEqual(status, 200)
        self.assertEqual(data["error"]["code"], -32602)

    def test_unapproved_origin_rejected(self):
        status, _ = self.post({"jsonrpc": "2.0", "id": 6, "method": "ping"},
                              self.mcp_token, origin="https://untrusted.example")
        self.assertEqual(status, 403)


if __name__ == "__main__":
    unittest.main()

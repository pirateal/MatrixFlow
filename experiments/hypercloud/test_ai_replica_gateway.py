import hashlib
import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer

from ai_inference.replica_gateway import GatewayError, ReplicaGateway


MANIFEST = {
    "model_id": "example/tiny-instruct",
    "source_repo": "example/tiny-instruct-gguf",
    "revision": "a" * 40,
    "model_format": "gguf",
    "quantization": "Q4_K_M",
    "sha256": hashlib.sha256(b"model").hexdigest(),
    "size_bytes": 5,
    "runtime": "llama.cpp",
    "runtime_version": "b4000",
    "tokenizer": "example/tokenizer",
    "chat_template_sha256": "b" * 64,
    "context_length": 2048,
    "memory_bytes": 1024,
    "architectures": ["x86_64"],
    "license": "Apache-2.0",
}
REPLICA = {
    "worker_id": "worker-a", "model_id": MANIFEST["model_id"],
    "model_sha256": MANIFEST["sha256"], "runtime": "llama.cpp",
    "runtime_version": "b4000", "architecture": "x86_64",
    "state": "ready", "free_memory_bytes": 4096,
    "active_requests": 0, "max_concurrency": 2,
}


class Handler(BaseHTTPRequestHandler):
    received = None

    def do_POST(self):
        length = int(self.headers["Content-Length"])
        Handler.received = json.loads(self.rfile.read(length))
        body = json.dumps({"choices": [{"message": {"role": "assistant", "content": "hello"}}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


class ReplicaGatewayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = HTTPServer(("127.0.0.1", 0), Handler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.endpoint = "http://127.0.0.1:%d" % cls.server.server_port

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=2)

    def setUp(self):
        Handler.received = None
        self.gateway = ReplicaGateway(MANIFEST)
        self.request = {"messages": [{"role": "user", "content": "hello"}]}

    def test_routes_to_ready_replica_and_returns_response(self):
        result = self.gateway.chat(self.request, [REPLICA], {"worker-a": self.endpoint})
        self.assertEqual(result["response"]["choices"][0]["message"]["content"], "hello")
        self.assertEqual(result["routing"]["worker_id"], "worker-a")
        self.assertFalse(Handler.received["stream"])

    def test_forwards_tool_schemas_but_does_not_execute_calls(self):
        tools = [{"type": "function", "function": {"name": "safe_demo", "parameters": {"type": "object"}}}]
        request = dict(self.request, tools=tools)
        self.gateway.chat(request, [REPLICA], {"worker-a": self.endpoint})
        self.assertEqual(Handler.received["tools"], tools)

    def test_preserves_assistant_tool_call_turns_without_executing_them(self):
        call = {"id": "call-1", "type": "function", "function": {
            "name": "safe_demo", "arguments": "{}"
        }}
        request = {"messages": [
            {"role": "assistant", "content": None, "tool_calls": [call]},
            {"role": "tool", "tool_call_id": "call-1", "content": "tool result"},
        ]}
        self.gateway.chat(request, [REPLICA], {"worker-a": self.endpoint})
        self.assertEqual(Handler.received["messages"][0]["tool_calls"], [call])
        self.assertEqual(Handler.received["messages"][1]["tool_call_id"], "call-1")

    def test_rejects_public_endpoint(self):
        with self.assertRaisesRegex(GatewayError, "public"):
            self.gateway.chat(self.request, [REPLICA], {"worker-a": "http://8.8.8.8:8080"})

    def test_rejects_credential_bearing_endpoint(self):
        with self.assertRaisesRegex(GatewayError, "credentials"):
            self.gateway.chat(self.request, [REPLICA], {"worker-a": "http://user:pass@127.0.0.1:8080"})

    def test_rejects_oversized_generation_request(self):
        with self.assertRaisesRegex(GatewayError, "max_tokens"):
            self.gateway.chat(dict(self.request, max_tokens=99999), [REPLICA], {"worker-a": self.endpoint})

    def test_rejects_message_payload_with_non_string_content(self):
        with self.assertRaisesRegex(GatewayError, "content must be text"):
            self.gateway.chat({"messages": [{"role": "user", "content": {"bad": True}}]}, [REPLICA], {"worker-a": self.endpoint})


if __name__ == "__main__":
    unittest.main(verbosity=2)

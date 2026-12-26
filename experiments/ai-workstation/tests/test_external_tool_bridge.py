"""Integration tests for the MatrixFlow external-provider round-trip bridge.

The upstream provider is a local deterministic mock. The only patched boundary is
URL validation, so the real workstation HTTP routes, auth, stream parsing, tool
allowlist, and second request are exercised without API keys or paid inference.
"""
import importlib.util
import json
import os
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.request import Request, urlopen
from urllib.error import HTTPError

os.environ["MF_SESSION_TOKEN"] = "mf-test-session-token"
SERVER_PATH = os.path.join(os.path.dirname(__file__), "..", "server.py")
spec = importlib.util.spec_from_file_location("matrixflow_workstation_test", SERVER_PATH)
app = importlib.util.module_from_spec(spec)
spec.loader.exec_module(app)

OBSERVED = {"openai": [], "ollama": [], "redirect_target_hit": False}


class MockProvider(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *_args):
        pass

    def do_GET(self):
        if self.path == "/redirect":
            self.send_response(302)
            self.send_header("Location", self.server.base + "/redirect-target")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if self.path == "/redirect-target":
            OBSERVED["redirect_target_hit"] = True
            self.send_response(200)
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"OK")
            return
        self.send_error(404)

    def _body(self):
        length = int(self.headers.get("Content-Length", "0"))
        return json.loads(self.rfile.read(length) or b"{}")

    def _sse(self, item):
        raw = ("data: " + json.dumps(item, separators=(",", ":")) + "\n\n").encode()
        self.wfile.write(raw)
        self.wfile.flush()

    def _ndjson(self, item):
        self.wfile.write((json.dumps(item, separators=(",", ":")) + "\n").encode())
        self.wfile.flush()

    def do_POST(self):
        payload = self._body()
        assert self.headers.get("Authorization") == "Bearer mock-provider-key"
        if self.path == "/v1/chat/completions":
            OBSERVED["openai"].append(payload)
            has_tool_result = any(m.get("role") == "tool" for m in payload.get("messages", []))
            if not has_tool_result and "stream_options" in payload:
                body=json.dumps({"error":{"message":"Unsupported parameter: stream_options"}}).encode()
                self.send_response(400)
                self.send_header("Content-Type","application/json")
                self.send_header("Content-Length",str(len(body)))
                self.send_header("Connection","close")
                self.end_headers()
                self.wfile.write(body)
                self.close_connection=True
                return
            if not has_tool_result and "max_tokens" in payload:
                body=json.dumps({"error":{"message":"Unsupported parameter: max_tokens. Use max_completion_tokens"}}).encode()
                self.send_response(400)
                self.send_header("Content-Type","application/json")
                self.send_header("Content-Length",str(len(body)))
                self.send_header("Connection","close")
                self.end_headers()
                self.wfile.write(body)
                self.close_connection=True
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            if has_tool_result:
                self._sse({"choices":[{"delta":{"content":"OpenAI mock received MatrixFlow's result."}}]})
                self._sse({"choices":[],"usage":{"prompt_tokens":31,"completion_tokens":9}})
            else:
                assert "max_completion_tokens" in payload
                if not payload.get("tools"):
                    self._sse({"choices":[{"delta":{"content":"OpenAI mock normal response without tool access."}}]})
                    self._sse({"choices":[],"usage":{"prompt_tokens":21,"completion_tokens":8}})
                else:
                    advertised = payload.get("tools", [])
                    names = [x.get("function",{}).get("name") for x in advertised]
                    assert names == ["get_runner_status", "run_matrixflow_matrix_probe"]
                    # Function names and JSON arguments are deliberately split across SSE
                    # frames to exercise fragmented streamed tool-call assembly.
                    self._sse({"choices":[{"delta":{"tool_calls":[{
                        "index":0,"id":"call-mf-matrix","type":"function",
                        "function":{"name":"run_matrixflow_","arguments":"{"}
                    }]}}]})
                    self._sse({"choices":[{"delta":{"tool_calls":[{
                        "index":0,"function":{"name":"matrix_probe","arguments":"}"}
                    }]}}]})
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            self.close_connection = True
            return
        if self.path == "/api/chat":
            OBSERVED["ollama"].append(payload)
            has_tool_result = any(m.get("role") == "tool" for m in payload.get("messages", []))
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.send_header("Connection", "close")
            self.end_headers()
            if has_tool_result:
                self._ndjson({"message":{"role":"assistant","content":"Ollama mock received the MatrixFlow result."},"done":False})
                self._ndjson({"done":True,"eval_count":11,"prompt_eval_count":28,"eval_duration":500000000,"total_duration":700000000})
            else:
                advertised = payload.get("tools", [])
                names = [x.get("function",{}).get("name") for x in advertised]
                assert names == ["get_runner_status", "run_matrixflow_matrix_probe"]
                self._ndjson({"message":{"role":"assistant","content":"","tool_calls":[{
                    "function":{"name":"run_matrixflow_matrix_probe","arguments":{}}
                }]},"done":False})
                self._ndjson({"done":True})
            self.close_connection = True
            return

        self.send_error(404)


class BridgeIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.provider = ThreadingHTTPServer(("127.0.0.1", 0), MockProvider)
        cls.provider_thread = threading.Thread(target=cls.provider.serve_forever, daemon=True)
        cls.provider_thread.start()
        host, port = cls.provider.server_address
        cls.base = "http://%s:%s" % (host, port)
        cls.provider.base = cls.base
        app._validate_external_base = lambda protocol, base_url: base_url.rstrip("/")
        cls.workstation = ThreadingHTTPServer(("127.0.0.1", 0), app.Handler)
        cls.workstation_thread = threading.Thread(target=cls.workstation.serve_forever, daemon=True)
        cls.workstation_thread.start()
        cls.api = "http://127.0.0.1:%s" % cls.workstation.server_address[1]
        cls.auth = {"Authorization": "Bearer mf-test-session-token"}

    @classmethod
    def tearDownClass(cls):
        cls.workstation.shutdown()
        cls.workstation.server_close()
        cls.provider.shutdown()
        cls.provider.server_close()

    def request(self, method, path, body=None, auth=True):
        headers = dict(self.auth) if auth else {}
        data = None
        if body is not None:
            data = json.dumps(body).encode()
            headers["Content-Type"] = "application/json"
        req = Request(self.api + path, data=data, headers=headers, method=method)
        try:
            with urlopen(req, timeout=15) as response:
                return response.status, response.read().decode()
        except HTTPError as exc:
            return exc.code, exc.read().decode()

    def configure(self, protocol, model):
        status, raw = self.request("POST", "/api/provider/config", {
            "protocol": protocol,
            "base_url": self.base + ("/v1" if protocol == "openai" else "/api"),
            "model": model,
            "api_key": "mock-provider-key"
        })
        self.assertEqual(status, 200, raw)
        self.assertTrue(json.loads(raw)["configured"])
        status, raw = self.request("GET", "/api/provider/status")
        self.assertEqual(status, 200)
        safe_status = json.loads(raw)
        self.assertTrue(safe_status["api_key_set"])
        self.assertNotIn("mock-provider-key", raw)

    def chat(self):
        app.CHAT_LAST_BY_IP["127.0.0.1"] = 0
        status, raw = self.request("POST", "/api/provider/chat", {
            "messages":[{"role":"user","content":"Run the matrix probe and tell me what it returned."}],
            "tools":True
        })
        self.assertEqual(status, 200, raw)
        return [json.loads(line) for line in raw.splitlines() if line.strip()]

    def test_session_auth_and_tool_allowlist(self):
        status, _ = self.request("GET", "/api/provider/status", auth=False)
        self.assertEqual(status, 401)
        with self.assertRaises(ValueError):
            app._matrixflow_tool_result("run_shell", {})
        with self.assertRaises(ValueError):
            app._matrixflow_tool_result("run_matrixflow_matrix_probe", {"command":"id"})
        with self.assertRaises(ValueError):
            app._matrixflow_tool_result("run_matrixflow_matrix_probe", [])

    def test_external_tool_bridge_is_opt_in(self):
        OBSERVED["openai"].clear()
        self.configure("openai", "mock-openai-model")
        app.CHAT_LAST_BY_IP["127.0.0.1"] = 0
        status, raw = self.request("POST", "/api/provider/chat", {
            "messages":[{"role":"user","content":"Say hello without using tools."}],
            "tools":False
        })
        self.assertEqual(status, 200, raw)
        events = [json.loads(line) for line in raw.splitlines() if line.strip()]
        self.assertFalse(any("tool_results" in e for e in events), events)
        self.assertTrue(any("normal response without tool access" in e.get("message",{}).get("content","") for e in events), events)
        self.assertFalse(any("tools" in item for item in OBSERVED["openai"]))

    def test_external_redirects_are_blocked(self):
        OBSERVED["redirect_target_hit"] = False
        request = Request(self.base + "/redirect",
                          headers={"Authorization":"Bearer mock-provider-key"})
        with self.assertRaises(HTTPError):
            app._external_urlopen(request, timeout=5)
        self.assertFalse(OBSERVED["redirect_target_hit"], "redirect target must not receive the provider request")

    def test_openai_sse_full_round_trip(self):
        OBSERVED["openai"].clear()
        self.configure("openai", "mock-openai-model")
        events = self.chat()
        self.assertTrue(any("tool_results" in e for e in events), events)
        tool_event = next(e for e in events if "tool_results" in e)
        self.assertTrue(tool_event["tool_results"][0]["result"]["ok"])
        self.assertIn("checksum", tool_event["tool_results"][0]["result"]["result"])
        self.assertTrue(any("OpenAI mock received" in e.get("message",{}).get("content","") for e in events), events)
        self.assertTrue(any(e.get("done") for e in events), events)
        self.assertEqual(len(OBSERVED["openai"]), 4)
        self.assertIn("stream_options", OBSERVED["openai"][0])
        self.assertNotIn("stream_options", OBSERVED["openai"][1])
        self.assertIn("max_completion_tokens", OBSERVED["openai"][2])
        followup = OBSERVED["openai"][3]["messages"]
        self.assertTrue(any(m.get("role") == "tool" for m in followup), followup)

    def test_ollama_ndjson_full_round_trip(self):
        OBSERVED["ollama"].clear()
        self.configure("ollama", "mock-ollama-model")
        events = self.chat()
        self.assertTrue(any("tool_results" in e for e in events), events)
        self.assertTrue(any("Ollama mock received" in e.get("message",{}).get("content","") for e in events), events)
        self.assertTrue(any(e.get("done") for e in events), events)
        self.assertEqual(len(OBSERVED["ollama"]), 2)
        followup = OBSERVED["ollama"][1]["messages"]
        self.assertTrue(any(m.get("role") == "tool" for m in followup), followup)


if __name__ == "__main__":
    unittest.main(verbosity=2)

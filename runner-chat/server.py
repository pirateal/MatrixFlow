#!/usr/bin/env python3
"""Open test-only web gateway for Ollama on a temporary GitHub Actions runner."""
import json
import os
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

MODEL = os.environ.get("OLLAMA_MODEL", "qwen3.5:4b")
THREADS = int(os.environ.get("OLLAMA_NUM_THREADS", os.cpu_count() or 1))
CONTEXT = int(os.environ.get("OLLAMA_NUM_CTX", "8192"))
OLLAMA = "http://127.0.0.1:11434"
WEB = Path(__file__).with_name("index.html")

class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        print("chat-server:", fmt % args, flush=True)

    def send_json(self, status, payload):
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/health":
            return self.send_json(200, {"ok": True, "model": MODEL, "threads": THREADS, "context": CONTEXT})
        if self.path == "/":
            data = WEB.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            return self.wfile.write(data)
        if self.path == "/api/models":
            return self.send_json(200, {"model": MODEL, "threads": THREADS, "context": CONTEXT})
        self.send_error(404)

    def do_POST(self):
        if self.path != "/api/chat":
            return self.send_error(404)
        response_started = False
        try:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length))
            messages = body.get("messages", [])
            if not isinstance(messages, list) or not messages:
                return self.send_json(400, {"error": "messages must be a non-empty array"})
            payload = json.dumps({
                "model": MODEL,
                "messages": messages,
                "stream": True,
                "keep_alive": -1,
                "options": {"num_ctx": CONTEXT, "num_thread": THREADS}
            }).encode()
            req = urllib.request.Request(
                OLLAMA + "/api/chat", data=payload,
                headers={"Content-Type": "application/json"}
            )
            with urllib.request.urlopen(req, timeout=1800) as response:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache, no-transform")
                self.send_header("X-Accel-Buffering", "no")
                self.send_header("Connection", "keep-alive")
                self.end_headers()
                response_started = True
                for raw in response:
                    item = json.loads(raw)
                    chunk = item.get("message", {}).get("content", "")
                    if chunk:
                        event = json.dumps({"token": chunk}, ensure_ascii=False)
                        self.wfile.write(("data: " + event + "\n\n").encode())
                        self.wfile.flush()
                    if item.get("done"):
                        self.wfile.write(b"data: {\"done\":true}\n\n")
                        self.wfile.flush()
                        break
        except Exception as exc:
            if response_started:
                print(f"chat-stream-error: {exc}", flush=True)
            else:
                try:
                    self.send_json(502, {"error": str(exc)})
                except (BrokenPipeError, ConnectionResetError):
                    pass

if __name__ == "__main__":
    print(f"Serving open test chat for {MODEL} with {THREADS} threads / {CONTEXT} context on :8080", flush=True)
    ThreadingHTTPServer(("0.0.0.0", 8080), Handler).serve_forever()

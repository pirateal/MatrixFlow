#!/usr/bin/env python3
"""Tiny standard-library HTTP service for MatrixFlow Browser Lite.

No desktop, Chromium, media stack, or third-party Python packages are installed.
The user's own browser renders the interface; this service provides a small
health/ping endpoint for measuring the connection and server response time.
"""
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import json
import time

ROOT = Path(__file__).resolve().parent
WEB_ROOT = ROOT / "web"


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(WEB_ROOT), **kwargs)

    def do_GET(self):
        if self.path == "/health":
            self._json({"status": "ok", "service": "matrixflow-browser-lite"})
            return
        if self.path == "/api/ping":
            self._json({"status": "ok", "server_time_ns": time.time_ns()})
            return
        if self.path == "/":
            self.path = "/index.html"
        super().do_GET()

    def _json(self, payload):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt, *args):
        # Keep routine requests quiet; errors remain visible through HTTP status.
        if args and str(args[1]).startswith("5"):
            super().log_message(fmt, *args)


def main():
    host = "0.0.0.0"
    port = 8080
    server = ThreadingHTTPServer((host, port), Handler)
    print(f"MatrixFlow Browser Lite listening on {host}:{port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()

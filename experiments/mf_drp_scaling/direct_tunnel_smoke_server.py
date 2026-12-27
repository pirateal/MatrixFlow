#!/usr/bin/env python3
"""Small authenticated HTTP endpoint used to smoke-test MatrixFlow live relay."""
from __future__ import annotations
import argparse
import hashlib
import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def handler_for(secret: str):
    class Handler(BaseHTTPRequestHandler):
        server_version = "MatrixFlowDirectHub/1.0"

        def _authorized(self) -> bool:
            return self.headers.get("Authorization", "") == f"Bearer {secret}"

        def _send(self, status: int, payload: dict):
            body = json.dumps(payload, separators=(",", ":")).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path != "/health":
                self._send(404, {"error": "not_found"})
                return
            if not self._authorized():
                self._send(403, {"error": "forbidden"})
                return
            self._send(200, {
                "status": "ready",
                "service": "MatrixFlow direct hub smoke",
                "unix_time": time.time(),
            })

        def do_POST(self):
            if self.path != "/echo":
                self._send(404, {"error": "not_found"})
                return
            if not self._authorized():
                self._send(403, {"error": "forbidden"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send(400, {"error": "invalid_content_length"})
                return
            if length < 0 or length > 16 * 1024 * 1024:
                self._send(413, {"error": "payload_too_large"})
                return
            payload = self.rfile.read(length)
            if len(payload) != length:
                self._send(400, {"error": "truncated_payload"})
                return
            self._send(200, {
                "status": "received",
                "bytes": len(payload),
                "sha256": hashlib.sha256(payload).hexdigest(),
                "unix_time": time.time(),
            })

        def log_message(self, fmt, *args):
            print("HTTP " + (fmt % args), flush=True)

    return Handler


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--secret", required=True)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    server = ThreadingHTTPServer(("0.0.0.0", args.port), handler_for(args.secret))
    print(f"MF_DRP_DIRECT_HUB_READY port={args.port}", flush=True)
    server.serve_forever(poll_interval=0.25)


if __name__ == "__main__":
    main()

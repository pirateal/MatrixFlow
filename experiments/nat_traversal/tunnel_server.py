#!/usr/bin/env python3
"""Small authenticated HTTP origin used by the MatrixFlow NAT traversal probe.

It deliberately exposes one bounded echo operation, not a shell or general proxy.
The server binds to loopback; cloudflared carries public HTTPS requests back to it.
"""
from __future__ import annotations

import argparse
import hmac
import json
import secrets
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MAX_BODY_BYTES = 4096


def make_handler(expected_token: str):
    class Handler(BaseHTTPRequestHandler):
        server_version = "MatrixFlowTunnelProbe/1.0"

        def _reply(self, status: int, payload: dict) -> None:
            body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path == "/health":
                self._reply(200, {"ok": True, "service": "matrixflow-tunnel-probe"})
                return
            self._reply(404, {"ok": False, "error": "not_found"})

        def do_POST(self) -> None:
            prefix = "/mfrc/v1/"
            supplied_token = self.path[len(prefix):] if self.path.startswith(prefix) else ""
            if not hmac.compare_digest(supplied_token, expected_token):
                self._reply(404, {"ok": False, "error": "not_found"})
                return

            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._reply(400, {"ok": False, "error": "invalid_content_length"})
                return
            if length <= 0 or length > MAX_BODY_BYTES:
                self._reply(413, {"ok": False, "error": "body_size_out_of_range"})
                return

            try:
                request = json.loads(self.rfile.read(length))
            except (json.JSONDecodeError, UnicodeDecodeError):
                self._reply(400, {"ok": False, "error": "invalid_json"})
                return
            if not isinstance(request, dict):
                self._reply(400, {"ok": False, "error": "json_object_required"})
                return

            nonce = request.get("nonce")
            worker = request.get("worker")
            if not isinstance(nonce, str) or not isinstance(worker, str):
                self._reply(400, {"ok": False, "error": "worker_and_nonce_required"})
                return

            # This response travels back through the same outbound-established tunnel.
            self._reply(200, {
                "ok": True,
                "server": "matrixflow-tunnel-probe",
                "received_worker": worker,
                "echo_nonce": nonce,
                "payload": request.get("payload"),
                "response_token": secrets.token_hex(8),
            })

        def log_message(self, _format: str, *_args) -> None:
            # Never log request paths: the path contains the temporary bearer token.
            return

    return Handler


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--token", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    if len(args.token) < 24:
        parser.error("token must contain at least 24 characters")
    server = ThreadingHTTPServer((args.host, args.port), make_handler(args.token))
    print(f"LISTENER_READY host={args.host} port={args.port}", flush=True)
    try:
        server.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Small authenticated HTTP service for the independent controller witness.

Deploy this only on the independent witness host. Put it behind MatrixFlow's
existing pinned TLS transport; the bearer secret is an additional application
authentication layer, not a replacement for TLS.
"""
from __future__ import annotations

import argparse
import hmac
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from controller_witness import WitnessAuthority


def make_handler(authority: WitnessAuthority, shared_secret: str):
    class Handler(BaseHTTPRequestHandler):
        server_version = "MatrixFlowWitness/0.1"

        def log_message(self, fmt, *args):
            # Never log headers or request bodies; they contain bearer material.
            print("[witness] " + (fmt % args), flush=True)

        def respond(self, status: int, payload: dict):
            body = json.dumps(payload, separators=(",", ":")).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def authorized(self) -> bool:
            supplied = self.headers.get("Authorization", "")
            expected = "Bearer " + shared_secret
            return hmac.compare_digest(supplied, expected)

        def do_GET(self):
            if not self.authorized():
                return self.respond(401, {"error": "WITNESS_AUTH_REQUIRED"})
            if self.path == "/v1/status":
                return self.respond(200, authority.status())
            return self.respond(404, {"error": "NOT_FOUND"})

        def do_POST(self):
            if not self.authorized():
                return self.respond(401, {"error": "WITNESS_AUTH_REQUIRED"})
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if size > 8192:
                    return self.respond(413, {"error": "BODY_TOO_LARGE"})
                payload = json.loads(self.rfile.read(size) or b"{}")
                if self.path == "/v1/claim":
                    result = authority.claim(payload.get("owner_id", ""),
                                             payload.get("lease_seconds", 15))
                elif self.path == "/v1/renew":
                    result = authority.renew(payload.get("owner_id", ""),
                                             payload.get("epoch", 0),
                                             payload.get("lease_token", ""),
                                             payload.get("lease_seconds", 15))
                elif self.path == "/v1/validate":
                    valid = authority.validate(payload.get("owner_id", ""),
                                               payload.get("epoch", 0),
                                               payload.get("lease_token", ""))
                    result = {"valid": valid}
                else:
                    return self.respond(404, {"error": "NOT_FOUND"})
                return self.respond(200, result)
            except PermissionError as exc:
                return self.respond(409, {"error": str(exc)})
            except (ValueError, TypeError, json.JSONDecodeError) as exc:
                return self.respond(400, {"error": str(exc) or "INVALID_ARGUMENT"})

    return Handler


def main():
    parser = argparse.ArgumentParser(description="MatrixFlow independent controller witness")
    parser.add_argument("--db", default="/var/lib/matrixflow/witness.sqlite3")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8790)
    parser.add_argument("--secret-env", default="MATRIXFLOW_WITNESS_SECRET")
    args = parser.parse_args()
    secret = os.environ.get(args.secret_env, "")
    if len(secret) < 32:
        parser.error(f"{args.secret_env} must contain at least 32 characters")
    authority = WitnessAuthority(args.db)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(authority, secret))
    print(f"MatrixFlow witness listening on {args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()

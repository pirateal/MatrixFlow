#!/usr/bin/env python3
"""Read-only MatrixFlow swarm API and browser control-center dashboard.

The server binds to loopback by default. Remote binding requires both an
explicit opt-in and a bearer token. It never accepts task execution commands.
"""
from __future__ import annotations

import argparse
import hmac
import json
import os
import sqlite3
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from pool_manager import HardwarePool
from resource_view import aggregate_resources

DASHBOARD = Path(__file__).with_name("dashboard.html")


def read_pool_snapshot(pool: HardwarePool) -> dict[str, Any]:
    """Read pool state without running snapshot()'s lease/heartbeat recovery."""
    database_uri = Path(pool.database).resolve().as_uri() + "?mode=ro"
    with sqlite3.connect(database_uri, uri=True, timeout=5) as db:
        db.row_factory = sqlite3.Row
        workers = [HardwarePool._worker_dict(row) for row in
                   db.execute("SELECT * FROM workers ORDER BY role,worker_id")]
        counts = {row["status"]: row["n"] for row in
                  db.execute("SELECT status,COUNT(*) n FROM tasks GROUP BY status")}
        events = [dict(row) for row in db.execute(
            "SELECT event_id,at,event,worker_id,task_id,detail_json "
            "FROM events ORDER BY event_id DESC LIMIT 100")]
    for event in events:
        event["detail"] = json.loads(event.pop("detail_json"))
    return {
        "pool": {
            "active_online": sum(w["status"] == "online" and w["role"] == "active" for w in workers),
            "standby_online": sum(w["status"] == "online" and w["role"] == "standby" for w in workers),
            "active_capacity": pool.active_capacity,
            "standby_capacity": pool.standby_capacity,
        },
        "workers": workers,
        "tasks": counts,
        "recent_events": events,
    }


def resource_document(pool: HardwarePool) -> dict[str, Any]:
    snapshot = read_pool_snapshot(pool)
    return {
        "schema_version": 1,
        "generated_unix_time": __import__("time").time(),
        "resources": aggregate_resources(snapshot),
        "pool": snapshot["pool"],
        "tasks": snapshot["tasks"],
        "recent_events": snapshot["recent_events"],
    }


def make_handler(pool: HardwarePool, bearer_token: str | None):
    class Handler(BaseHTTPRequestHandler):
        server_version = "MatrixFlowControlCenter/1"

        def log_message(self, fmt, *args):
            # Keep access logs concise; do not log credentials or request bodies.
            print("matrixflow-control-center:", fmt % args)

        def _authorized(self) -> bool:
            if bearer_token is None:
                return True
            supplied = self.headers.get("Authorization", "")
            expected = "Bearer " + bearer_token
            return hmac.compare_digest(supplied, expected)

        def _json(self, status: int, value: dict[str, Any]):
            body = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if not self._authorized():
                self._json(401, {"error": "unauthorized"})
                return
            if self.path in ("/", "/index.html"):
                try:
                    body = DASHBOARD.read_bytes()
                except OSError:
                    self._json(503, {"error": "dashboard asset unavailable"})
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Security-Policy",
                                 "default-src 'self'; script-src 'self' 'unsafe-inline'; "
                                 "style-src 'self' 'unsafe-inline'; connect-src 'self'; "
                                 "img-src 'self' data:")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/healthz":
                self._json(200, {"status": "ok", "service": "matrixflow-control-center"})
            elif self.path == "/api/v1/resources":
                try:
                    self._json(200, resource_document(pool))
                except Exception as exc:
                    self._json(503, {"error": "resource snapshot unavailable",
                                     "detail": type(exc).__name__})
            else:
                self._json(404, {"error": "not found"})

        def do_POST(self):
            self._json(405, {"error": "read-only API; POST is disabled"})

        def do_PUT(self):
            self._json(405, {"error": "read-only API; PUT is disabled"})

        def do_DELETE(self):
            self._json(405, {"error": "read-only API; DELETE is disabled"})

    return Handler


def serve(host: str, port: int, database: str, active_capacity: int,
          standby_capacity: int, token: str | None):
    if host not in ("127.0.0.1", "::1", "localhost") and not token:
        raise SystemExit("refusing remote bind without --token / MATRIXFLOW_DASHBOARD_TOKEN")
    if host not in ("127.0.0.1", "::1", "localhost") and os.getenv(
            "MATRIXFLOW_DASHBOARD_ALLOW_REMOTE") != "1":
        raise SystemExit("remote bind requires MATRIXFLOW_DASHBOARD_ALLOW_REMOTE=1")
    pool = HardwarePool(database, active_capacity, standby_capacity)
    server = ThreadingHTTPServer((host, port), make_handler(pool, token))
    print(f"MatrixFlow control center listening on http://{host}:{server.server_port}/", flush=True)
    print("Read-only API: /api/v1/resources | health: /healthz", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping MatrixFlow control center.", flush=True)
    finally:
        server.server_close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--db", default=os.getenv("MATRIXFLOW_POOL_DB", "matrixflow-pool.sqlite3"))
    parser.add_argument("--active-capacity", type=int, default=4)
    parser.add_argument("--standby-capacity", type=int, default=4)
    parser.add_argument("--token", default=os.getenv("MATRIXFLOW_DASHBOARD_TOKEN"))
    args = parser.parse_args()
    serve(args.host, args.port, args.db, args.active_capacity, args.standby_capacity, args.token)


if __name__ == "__main__":
    main()

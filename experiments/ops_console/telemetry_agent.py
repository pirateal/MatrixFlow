#!/usr/bin/env python3
"""Read-only telemetry bridge for the MatrixFlow operations console.

Reads a JSON snapshot written by trusted local MatrixFlow services. It never
executes commands, exposes environment variables, or accepts control requests.
Bind to loopback and place behind an authenticated/private reverse proxy.
"""
from __future__ import annotations
import argparse
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ALLOWED_STATES = {"ACTIVE", "STANDBY", "REPLICA", "OFFLINE", "DRAINING", "PREPARING"}
MAX_SNAPSHOT_BYTES = 1_000_000

def sanitize(raw: object) -> dict:
    if not isinstance(raw, dict):
        raise ValueError("snapshot must be an object")
    workers = []
    for item in raw.get("workers", []):
        if not isinstance(item, dict):
            continue
        state = str(item.get("state", "OFFLINE")).upper()
        if state not in ALLOWED_STATES:
            state = "OFFLINE"
        workers.append({
            "id": str(item.get("id", "worker-unknown"))[:64],
            "role": str(item.get("role", "worker"))[:32],
            "arch": str(item.get("arch", "unknown"))[:32],
            "state": state,
            "cpu": max(0, min(100, int(item.get("cpu", 0)))),
            "mem": max(0, min(100, int(item.get("mem", 0)))),
        })
    flows = []
    for item in raw.get("flows", []):
        if not isinstance(item, dict):
            continue
        flows.append({
            "source": str(item.get("source", ""))[:64],
            "destination": str(item.get("destination", ""))[:64],
            "channel": str(item.get("channel", "data"))[:32],
            "rate_mbps": max(0, min(1_000_000, float(item.get("rate_mbps", 0)))),
        })
    return {
        "generated_at": str(raw.get("generated_at", ""))[:64],
        "workers": workers[:256],
        "links_count": max(0, min(4096, int(raw.get("links_count", 0)))),
        "services_count": max(0, min(1024, int(raw.get("services_count", 0)))),
        "handover_state": str(raw.get("handover_state", "IDLE"))[:32],
        "flows": flows[:1024],
    }

class Handler(BaseHTTPRequestHandler):
    snapshot = Path(os.environ.get("MATRIXFLOW_STATUS_FILE", "/var/lib/matrixflow/status.json"))
    def do_GET(self):
        if self.path == "/healthz":
            body = b'{"ok":true}'
            self.send_response(200)
        elif self.path == "/api/v1/status":
            try:
                if not self.snapshot.exists():
                    raise FileNotFoundError
                if self.snapshot.stat().st_size > MAX_SNAPSHOT_BYTES:
                    raise ValueError("snapshot too large")
                raw = json.loads(self.snapshot.read_text(encoding="utf-8"))
                body = json.dumps(sanitize(raw), separators=(",", ":")).encode()
                self.send_response(200)
            except FileNotFoundError:
                body = b'{"error":"telemetry snapshot not yet available"}'
                self.send_response(503)
            except (ValueError, TypeError, OSError, json.JSONDecodeError):
                body = b'{"error":"invalid telemetry snapshot"}'
                self.send_response(503)
        else:
            body = b'{"error":"not found"}'
            self.send_response(404)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)
    def log_message(self, *_):
        return

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    if args.host not in {"127.0.0.1", "::1", "localhost"}:
        parser.error("telemetry agent must bind to loopback; use a private authenticated proxy")
    ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()

if __name__ == "__main__":
    main()

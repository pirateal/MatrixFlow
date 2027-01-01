#!/usr/bin/env python3
"""Serve the MatrixFlow friends showcase with an optional read-only status adapter.

Set MATRIXFLOW_SHOWCASE_STATUS_FILE to a JSON file produced by a trusted local
MatrixFlow controller/status exporter. This server never starts workers or AI jobs.
"""
from __future__ import annotations

import json
import math
import os
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "docs" / "showcase"
STATUS_FILE = os.environ.get("MATRIXFLOW_SHOWCASE_STATUS_FILE")


def read_status() -> dict:
    if not STATUS_FILE:
        return {"connected": False, "workers": [], "ai_runtime": {"summary": "No AI runtime adapter configured."}}
    path = Path(STATUS_FILE).expanduser()
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"connected": False, "workers": [], "error": "Configured status file could not be read."}
    workers = []
    for item in raw.get("workers", []) if isinstance(raw, dict) else []:
        if not isinstance(item, dict):
            continue
        workers.append({
            "id": str(item.get("id", "unknown"))[:80],
            "architecture": str(item.get("architecture", "unknown"))[:40],
            "state": str(item.get("state", "unknown"))[:40],
            "cpu_percent": item.get("cpu_percent") if isinstance(item.get("cpu_percent"), (int, float)) and math.isfinite(item.get("cpu_percent")) else None,
        })
    ai = raw.get("ai_runtime", {}) if isinstance(raw, dict) else {}
    summary = ai.get("summary") if isinstance(ai, dict) else None
    return {"connected": True, "workers": workers,
            "ai_runtime": {"summary": str(summary)[:240] if summary else "No AI runtime details supplied."}}


class Handler(SimpleHTTPRequestHandler):
    def do_GET(self):
        if self.path.split("?", 1)[0] == "/api/status":
            body = json.dumps(read_status()).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if self.path in ("/", "/index.html"):
            self.path = "/index.html"
        return super().do_GET()

    def log_message(self, fmt, *args):
        print("showcase:", fmt % args)


if __name__ == "__main__":
    os.chdir(ROOT)
    print("MatrixFlow showcase: http://127.0.0.1:8765")
    print("Live status adapter:", STATUS_FILE or "not configured (honest demo mode)")
    ThreadingHTTPServer(("127.0.0.1", 8765), Handler).serve_forever()

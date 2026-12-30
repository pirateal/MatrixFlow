#!/usr/bin/env python3
"""MatrixFlow Agent World development server (standard library only).

The initial world is explicitly a visual/demo state. It does not impersonate
live model agents or execute their tasks. The API is designed for a later
adapter to the Matrix BBS control plane.
"""
from __future__ import annotations

import json
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent
WEB = ROOT / "web"

AGENTS = [
    {"id": "director", "name": "World Director", "role": "Supervisor",
     "model": "TBD — supervisor model qualification", "runner": "control-plane",
     "status": "planning", "color": "#f2c66d", "position": [-2, 0.8, -2],
     "task": "Coordinate the village build and enforce project rules"},
    {"id": "architect", "name": "Architect", "role": "World design",
     "model": "TBD — coding-agent adapter", "runner": "runner-01",
     "status": "idle", "color": "#58b9ff", "position": [-9, 0.8, -5],
     "task": "Plan the island and building layout"},
    {"id": "engineer", "name": "Engineer", "role": "Programming",
     "model": "TBD — coding-agent adapter", "runner": "runner-02",
     "status": "idle", "color": "#ff9b55", "position": [8, 0.8, -4],
     "task": "Prepare the agent-world API integration"},
    {"id": "artist", "name": "Artist", "role": "3D assets",
     "model": "TBD — asset-agent adapter", "runner": "runner-03",
     "status": "idle", "color": "#7ed6a5", "position": [7, 0.8, 7],
     "task": "Create avatar and building assets"},
    {"id": "tester", "name": "Tester", "role": "Quality assurance",
     "model": "TBD — test-agent adapter", "runner": "runner-04",
     "status": "idle", "color": "#b79cff", "position": [-8, 0.8, 7],
     "task": "Define acceptance tests and inspect integrations"},
]

TASKS = [
    {"id": "W-001", "title": "Create island and village layout", "owner": "Architect", "status": "planned"},
    {"id": "W-002", "title": "Build agent avatars and identities", "owner": "Artist", "status": "planned"},
    {"id": "W-003", "title": "Connect world state to Matrix BBS", "owner": "Engineer", "status": "planned"},
    {"id": "W-004", "title": "Qualify supervisor model and policy", "owner": "World Director", "status": "planned"},
    {"id": "W-005", "title": "Verify agent activity and recovery", "owner": "Tester", "status": "planned"},
]

EVENTS = [
    {"time": "BOOT", "agent": "World Director", "message": "World scene initialised. Demo mode — no live agents connected."},
    {"time": "BOOT", "agent": "System", "message": "Five agent identities loaded; Matrix BBS adapter is the next integration stage."},
]


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(WEB), **kwargs)

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/":
            self.path = "/index.html"
            return super().do_GET()
        if path == "/api/health":
            return self.send_json({"status": "ok", "service": "matrixflow-agent-world", "mode": "demo"})
        if path == "/api/state":
            return self.send_json({
                "project": "MatrixFlow Agent World",
                "mode": "demo",
                "live_agents": 0,
                "agents": AGENTS,
                "tasks": TASKS,
                "events": EVENTS,
            })
        return super().do_GET()

    def send_json(self, data):
        body = json.dumps(data).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt, *args):
        if args and str(args[1]).startswith("5"):
            super().log_message(fmt, *args)


def main():
    host, port = "127.0.0.1", 8765
    server = ThreadingHTTPServer((host, port), Handler)
    print(f"MatrixFlow Agent World: http://localhost:{port}", flush=True)
    print("Demo mode: avatars are visual placeholders, not live AI agents.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()

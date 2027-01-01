#!/usr/bin/env python3
"""MatrixFlow Hypercloud live dashboard API.

This server reports only observed local control-plane state. Missing databases,
unreachable adapters and unconfigured services are reported as unavailable;
the dashboard never fabricates workers, routes, tasks or storage replicas.
"""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_POOL_DB = Path(os.environ.get("MATRIXFLOW_POOL_DB", ROOT / "var" / "hypercloud" / "pool.sqlite3"))
DEFAULT_STORAGE_ROOT = Path(os.environ.get("MATRIXFLOW_STORAGE_ROOT", ROOT / "var" / "hypercloud" / "storage"))
WEB_ROOT = Path(__file__).with_name("web")


def read_pool(path: Path) -> dict:
    if not path.is_file():
        return {"state": "unavailable", "reason": "pool database not found", "workers": [], "tasks": {}}
    try:
        db = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=2)
        db.row_factory = sqlite3.Row
        workers = [dict(row) for row in db.execute(
            "SELECT worker_id,status,role,architecture,last_seen,registered_at,promoted_at "
            "FROM workers ORDER BY role,worker_id"
        )]
        for worker in workers:
            worker["online"] = worker["status"] == "online" and time.time() - worker["last_seen"] <= 45
            worker["age_seconds"] = max(0, round(time.time() - worker["last_seen"], 1))
        task_counts = {row["status"]: row["n"] for row in db.execute(
            "SELECT status,COUNT(*) n FROM tasks GROUP BY status"
        )}
        events = []
        try:
            events = [dict(row) for row in db.execute(
                "SELECT event_id,at,event,worker_id,task_id,detail_json FROM events "
                "ORDER BY event_id DESC LIMIT 30"
            )]
            for event in events:
                event["detail"] = json.loads(event.pop("detail_json"))
        except sqlite3.Error:
            pass
        db.close()
        return {"state": "online", "workers": workers, "tasks": task_counts, "events": events}
    except (sqlite3.Error, OSError) as exc:
        return {"state": "error", "reason": str(exc), "workers": [], "tasks": {}}


def read_storage(root: Path) -> dict:
    if not root.is_dir():
        return {"state": "unavailable", "reason": "storage root not found", "nodes": []}
    nodes = []
    for index in sorted(root.glob("*/index.sqlite3")):
        node_id = index.parent.name
        try:
            db = sqlite3.connect(f"file:{index}?mode=ro", uri=True, timeout=2)
            blobs = db.execute("SELECT COUNT(*) FROM blobs").fetchone()[0]
            complete = db.execute("SELECT COUNT(*) FROM blobs WHERE complete=1").fetchone()[0]
            chunks = db.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
            db.close()
            nodes.append({"node_id": node_id, "state": "online", "blobs": blobs,
                          "complete_blobs": complete, "chunks": chunks})
        except sqlite3.Error as exc:
            nodes.append({"node_id": node_id, "state": "error", "reason": str(exc)})
    return {"state": "online" if nodes else "unavailable",
            "reason": None if nodes else "no storage node indexes found", "nodes": nodes}


def snapshot(pool_db: Path, storage_root: Path) -> dict:
    pool = read_pool(pool_db)
    storage = read_storage(storage_root)
    online = sum(1 for worker in pool["workers"] if worker.get("online"))
    return {
        "product": "MatrixFlow Hypercloud",
        "observed_at": time.time(),
        "mode": "read-only-observation",
        "overall": "online" if pool["state"] == "online" else "degraded",
        "components": {
            "hardware_pool": pool,
            "routed_network": {"state": "not_connected",
                "reason": "No live routed-device telemetry adapter is configured"},
            "distributed_storage": storage,
            "agent_services": {"state": "not_connected",
                "reason": "No live agent-service telemetry adapter is configured"},
        },
        "summary": {"workers_online": online, "workers_known": len(pool["workers"]),
                    "storage_nodes": len(storage["nodes"]),
                    "tasks": pool.get("tasks", {})},
    }


class Handler(BaseHTTPRequestHandler):
    pool_db: Path
    storage_root: Path

    def _send(self, status: int, content_type: str, data: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path == "/api/status":
            body = json.dumps(snapshot(self.pool_db, self.storage_root), separators=(",", ":")).encode()
            self._send(200, "application/json; charset=utf-8", body)
            return
        if path in ("/", "/index.html"):
            page = (WEB_ROOT / "index.html").read_bytes()
            self._send(200, "text/html; charset=utf-8", page)
            return
        self._send(404, "text/plain; charset=utf-8", b"Not found")

    def log_message(self, fmt: str, *args: object) -> None:
        print("hypercloud-http:", fmt % args)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8787)
    parser.add_argument("--pool-db", type=Path, default=DEFAULT_POOL_DB)
    parser.add_argument("--storage-root", type=Path, default=DEFAULT_STORAGE_ROOT)
    args = parser.parse_args()
    Handler.pool_db = args.pool_db
    Handler.storage_root = args.storage_root
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"Hypercloud dashboard: http://{args.host}:{args.port}")
    print(f"Pool DB: {args.pool_db}")
    print(f"Storage root: {args.storage_root}")
    server.serve_forever()


if __name__ == "__main__":
    main()

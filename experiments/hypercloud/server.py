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
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

EXPERIMENTS_ROOT = Path(__file__).resolve().parents[1]
if str(EXPERIMENTS_ROOT) not in sys.path:
    sys.path.insert(0, str(EXPERIMENTS_ROOT))

from hardware_pool.pool_manager import HardwarePool
from hardware_pool.elastic_scaler import ElasticScaler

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
        settings = {}
        try:
            settings = {row["key"]: row["value"] for row in db.execute(
                "SELECT key,value FROM pool_settings"
            )}
        except sqlite3.Error:
            pass
        virtual_machines = []
        virtualization_registry = {"state": "not_configured",
                                   "reason": "virtual_machines table not found"}
        try:
            vm_rows = db.execute(
                "SELECT vm_id,spec_json,state,pid,created_at,updated_at,last_exit_code "
                "FROM virtual_machines ORDER BY created_at,vm_id"
            ).fetchall()
            virtualization_registry = {"state": "configured", "reason": None}
            for vm in vm_rows:
                try:
                    spec = json.loads(vm["spec_json"])
                except (TypeError, ValueError):
                    spec = {}
                virtual_machines.append({
                    "vm_id": vm["vm_id"],
                    "state": vm["state"],
                    "pid": vm["pid"],
                    "architecture": spec.get("architecture"),
                    "vcpus": spec.get("vcpus"),
                    "memory_mb": spec.get("memory_mb"),
                    "acceleration": spec.get("acceleration"),
                    "created_at": vm["created_at"],
                    "updated_at": vm["updated_at"],
                    "last_exit_code": vm["last_exit_code"],
                })
        except sqlite3.Error:
            pass
        roles = [worker["role"] for worker in workers if worker["online"]]
        elastic = {
            "state": "configured" if settings else "not_configured",
            "base_active_capacity": int(settings["base_active_capacity"]) if settings.get("base_active_capacity", "").isdigit() else None,
            "target_active_capacity": int(settings["active_target_capacity"]) if settings.get("active_target_capacity", "").isdigit() else None,
            "max_capacity": int(settings["max_capacity"]) if settings.get("max_capacity", "").isdigit() else None,
            "active_online": roles.count("active"),
            "standby_online": roles.count("standby"),
            "draining_online": roles.count("draining"),
        }
        db.close()
        return {"state": "online", "workers": workers, "tasks": task_counts,
                "events": events, "elastic": elastic,
                "virtual_machines": virtual_machines,
                "virtualization_registry": virtualization_registry}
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


def snapshot(pool_db: Path, storage_root: Path, elastic_scaling_enabled: bool = False) -> dict:
    pool = read_pool(pool_db)
    storage = read_storage(storage_root)
    online = sum(1 for worker in pool["workers"] if worker.get("online"))
    elastic = dict(pool.get("elastic", {"state": "not_configured"}))
    elastic["controller"] = "enabled" if elastic_scaling_enabled else "observation_only"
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
            "virtual_machines": {
                "state": pool.get("virtualization_registry", {}).get("state", "not_configured"),
                "reason": pool.get("virtualization_registry", {}).get("reason"),
                "instances": pool.get("virtual_machines", []),
            },
            "agent_services": {"state": "not_connected",
                "reason": "No live agent-service telemetry adapter is configured"},
            "elastic_scaling": elastic,
        },
        "summary": {"workers_online": online, "workers_known": len(pool["workers"]),
                    "storage_nodes": len(storage["nodes"]),
                    "elastic_active": elastic.get("active_online", 0),
                    "elastic_standby": elastic.get("standby_online", 0),
                    "elastic_draining": elastic.get("draining_online", 0),
                    "vms_running": sum(vm.get("state") == "running" for vm in pool.get("virtual_machines", [])),
                    "vms_known": len(pool.get("virtual_machines", [])),
                    "tasks": pool.get("tasks", {})},
    }


class Handler(BaseHTTPRequestHandler):
    pool_db: Path
    storage_root: Path
    elastic_scaling_enabled: bool = False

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
            body = json.dumps(snapshot(self.pool_db, self.storage_root, self.elastic_scaling_enabled), separators=(",", ":")).encode()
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
    parser.add_argument("--enable-elastic-scaling", action="store_true",
                        help="Run the demand/idle policy against registered warm workers")
    parser.add_argument("--base-active-workers", type=int, default=4)
    parser.add_argument("--max-active-workers", type=int, default=8)
    parser.add_argument("--scale-up-queue-threshold", type=int, default=4)
    parser.add_argument("--scale-down-idle-seconds", type=float, default=30.0)
    parser.add_argument("--scale-poll-interval", type=float, default=2.0)
    args = parser.parse_args()
    Handler.pool_db = args.pool_db
    Handler.storage_root = args.storage_root
    Handler.elastic_scaling_enabled = args.enable_elastic_scaling
    stop_event = threading.Event()
    if args.enable_elastic_scaling:
        if args.base_active_workers < 1 or args.max_active_workers < args.base_active_workers:
            parser.error("worker limits must satisfy 1 <= base-active-workers <= max-active-workers")
        manager = HardwarePool(
            args.pool_db,
            active_capacity=args.base_active_workers,
            standby_capacity=args.max_active_workers - args.base_active_workers,
        )
        scaler = ElasticScaler(
            manager,
            minimum_active=args.base_active_workers,
            maximum_active=args.max_active_workers,
            scale_up_queue_threshold=args.scale_up_queue_threshold,
            idle_timeout_seconds=args.scale_down_idle_seconds,
        )
        thread = threading.Thread(
            target=scaler.run_forever,
            args=(stop_event,),
            kwargs={"interval_seconds": args.scale_poll_interval},
            daemon=True,
            name="hypercloud-elastic-scaler",
        )
        thread.start()
        print("Elastic scaling: enabled (registered warm standby workers only)")
    else:
        print("Elastic scaling: observation only; pass --enable-elastic-scaling to activate policy")
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"Hypercloud dashboard: http://{args.host}:{args.port}")
    print(f"Pool DB: {args.pool_db}")
    print(f"Storage root: {args.storage_root}")
    try:
        server.serve_forever()
    finally:
        stop_event.set()
        server.server_close()


if __name__ == "__main__":
    main()

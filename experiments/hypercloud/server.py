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
import secrets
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
from hypercloud.vm_control import VmCommandQueue, VmCommandError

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
        vm_commands = []
        virtualization_registry = {"state": "not_configured",
                                   "reason": "controller VM command tables not found"}
        try:
            vm_rows = db.execute(
                "SELECT vm_id,worker_id,image_id,guest_architecture,vcpus,memory_mb,acceleration,"
                "state,disk_bytes,created_at,updated_at,last_command_id,worker_seen_at "
                "FROM vm_instances ORDER BY created_at,vm_id"
            ).fetchall()
            observed_at=time.time()
            virtual_machines=[]
            for vm in vm_rows:
                item=dict(vm)
                seen=item.get("worker_seen_at")
                item["health"]="unknown" if seen is None else ("reachable" if observed_at-float(seen)<=90 else "unreachable")
                if item["state"]=="running" and item["health"]=="unreachable":
                    item["state"]="unreachable"
                virtual_machines.append(item)
            command_rows = db.execute(
                "SELECT command_id,request_id,operation,target_worker,guest_architecture,payload_json,"
                "state,attempts,error,created_at,updated_at,result_json "
                "FROM vm_commands ORDER BY created_at DESC LIMIT 50"
            ).fetchall()
            for command in command_rows:
                item = dict(command)
                item["payload"] = json.loads(item.pop("payload_json"))
                item["result"] = json.loads(item.pop("result_json")) if item.get("result_json") else None
                vm_commands.append(item)
            vm_checkpoints = []
            try:
                checkpoint_rows=db.execute(
                    "SELECT command_id,blob_id,source_worker,replica_workers_json,sha256,size_bytes,"
                    "guest_architecture,state,error,updated_at FROM vm_checkpoint_replications "
                    "ORDER BY updated_at DESC LIMIT 50"
                ).fetchall()
                worker_by_id={worker["worker_id"]:worker for worker in workers}
                vm_by_id={vm["vm_id"]:vm for vm in virtual_machines}
                for checkpoint in checkpoint_rows:
                    item=dict(checkpoint)
                    item["replica_workers"]=json.loads(item.pop("replica_workers_json"))
                    command_row=db.execute("SELECT payload_json FROM vm_commands WHERE command_id=?",
                                            (item["command_id"],)).fetchone()
                    payload=json.loads(command_row["payload_json"]) if command_row else {}
                    source_vm_id=payload.get("vm_id")
                    item["source_vm_id"]=source_vm_id
                    source_vm=vm_by_id.get(source_vm_id)
                    item["image_id"]=source_vm.get("image_id") if source_vm else None
                    item["replica_status"]=[
                        {"worker_id":worker_id,
                         "online":bool(worker_by_id.get(worker_id,{}).get("online")),
                         "role":worker_by_id.get(worker_id,{}).get("role","unknown")}
                        for worker_id in item["replica_workers"]
                    ]
                    vm_checkpoints.append(item)
            except sqlite3.Error:
                vm_checkpoints=[]
            virtualization_registry = {"state": "configured", "reason": None}
        except sqlite3.Error:
            vm_checkpoints = []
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
                "vm_commands": vm_commands,
                "vm_checkpoints": vm_checkpoints,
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
                "commands": pool.get("vm_commands", []),
                "checkpoints": pool.get("vm_checkpoints", []),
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
    vm_api_token: str | None = None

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
        if path == "/api/vms":
            data = read_pool(self.pool_db)
            body = json.dumps({"instances": data.get("virtual_machines", []),
                               "commands": data.get("vm_commands", []),
                               "checkpoints": data.get("vm_checkpoints", [])}, separators=(",", ":")).encode()
            self._send(200, "application/json; charset=utf-8", body)
            return
        if path in ("/", "/index.html"):
            page = (WEB_ROOT / "index.html").read_bytes()
            self._send(200, "text/html; charset=utf-8", page)
            return
        self._send(404, "text/plain; charset=utf-8", b"Not found")

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        if path not in ("/api/vms/create", "/api/vms/stop", "/api/vms/checkpoint", "/api/vms/restore"):
            self._send(404, "text/plain; charset=utf-8", b"Not found")
            return
        token = self.vm_api_token
        supplied = self.headers.get("Authorization", "")
        if not token:
            self._send(503, "application/json; charset=utf-8", b'{"error":"VM control API is disabled; configure MATRIXFLOW_VM_API_TOKEN"}')
            return
        if not supplied.startswith("Bearer ") or not secrets.compare_digest(supplied[7:], token):
            self._send(401, "application/json; charset=utf-8", b'{"error":"unauthorized"}')
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length < 2 or length > 8192:
                raise ValueError("request body must be between 2 and 8192 bytes")
            body = json.loads(self.rfile.read(length))
            if not isinstance(body, dict):
                raise ValueError("request body must be a JSON object")
            queue = VmCommandQueue(self.pool_db)
            if path == "/api/vms/create":
                allowed = {"request_id", "image_id", "architecture", "vcpus", "memory_mb",
                           "acceleration", "timeout_seconds", "target_worker"}
                if set(body) - allowed:
                    raise ValueError("unsupported VM create request fields")
                if not {"request_id", "image_id", "architecture"} <= set(body):
                    raise ValueError("request_id, image_id and architecture are required")
                target_worker = body.get("target_worker")
                if target_worker:
                    pool_state = read_pool(self.pool_db)
                    worker = next((item for item in pool_state.get("workers", [])
                                   if item["worker_id"] == target_worker), None)
                    if not worker or not worker.get("online"):
                        raise ValueError("target worker is not currently online")
                    if worker.get("role") != "active":
                        raise ValueError("target worker is not in the active pool")
                    if worker.get("architecture") != body["architecture"]:
                        raise ValueError("target worker architecture does not match guest")
                command = queue.enqueue_create(**body)
            elif path == "/api/vms/stop":
                if set(body) != {"request_id", "vm_id", "target_worker"}:
                    raise ValueError("stop requires request_id, vm_id and target_worker only")
                instance = next((item for item in queue.list_instances()
                                 if item["vm_id"] == body["vm_id"]), None)
                if not instance or instance["state"] != "running":
                    raise ValueError("VM is not registered as running")
                if instance["worker_id"] != body["target_worker"]:
                    raise ValueError("stop target does not own this VM")
                command = queue.enqueue_stop(**body)
            elif path == "/api/vms/checkpoint":
                allowed = {"request_id", "vm_id", "target_worker", "chunk_size"}
                if set(body) - allowed or not {"request_id", "vm_id", "target_worker"} <= set(body):
                    raise ValueError("checkpoint requires request_id, vm_id and target_worker; optional chunk_size")
                instance = next((item for item in queue.list_instances() if item["vm_id"] == body["vm_id"]), None)
                if not instance or instance["state"] != "stopped":
                    raise ValueError("only a controller-confirmed stopped VM can be checkpointed")
                if instance["worker_id"] != body["target_worker"]:
                    raise ValueError("checkpoint target does not own this VM")
                pool_state = read_pool(self.pool_db)
                worker = next((item for item in pool_state.get("workers", [])
                               if item["worker_id"] == body["target_worker"]), None)
                if not worker or not worker.get("online") or worker.get("role") != "active":
                    raise ValueError("checkpoint worker is not currently online and active")
                command = queue.enqueue_checkpoint(**body)
            else:
                allowed = {"request_id", "source_vm_id", "blob_id", "image_id", "target_worker",
                           "vcpus", "memory_mb", "acceleration", "timeout_seconds"}
                required = {"request_id", "source_vm_id", "blob_id", "image_id", "target_worker"}
                if set(body) - allowed or not required <= set(body):
                    raise ValueError("restore requires request_id, source_vm_id, blob_id, image_id and target_worker")
                instance = next((item for item in queue.list_instances()
                                 if item["vm_id"] == body["source_vm_id"]), None)
                if not instance or instance["state"] != "stopped":
                    raise ValueError("only a controller-confirmed stopped VM can be restored")
                pool_state = read_pool(self.pool_db)
                source_worker = next((item for item in pool_state.get("workers", [])
                                      if item["worker_id"] == instance["worker_id"]), None)
                source_seen = instance.get("worker_seen_at")
                if (not source_worker or not source_worker.get("online")
                    or source_seen is None or time.time() - float(source_seen) > 90):
                    raise ValueError("restore requires a live source worker with a recent VM-state heartbeat; unreachable-source failover is fenced off")
                worker = next((item for item in pool_state.get("workers", [])
                               if item["worker_id"] == body["target_worker"]), None)
                if not worker or not worker.get("online") or worker.get("role") != "active":
                    raise ValueError("restore target must be an online active worker")
                if worker.get("architecture") != instance["guest_architecture"]:
                    raise ValueError("restore target architecture does not match source VM")
                if body["target_worker"] == instance["worker_id"]:
                    raise ValueError("restore target must differ from source worker")
                try:
                    with sqlite3.connect(self.pool_db) as db:
                        candidates = db.execute(
                            "SELECT r.replica_workers_json,r.sha256,r.size_bytes,r.guest_architecture,c.payload_json "
                            "FROM vm_checkpoint_replications r JOIN vm_commands c ON c.command_id=r.command_id "
                            "WHERE r.blob_id=? AND r.state='complete' AND c.operation='checkpoint' "
                            "ORDER BY r.updated_at DESC", (body["blob_id"],)
                        ).fetchall()
                except sqlite3.Error as exc:
                    raise ValueError("verified checkpoint replica inventory is unavailable") from exc
                eligible = False
                for replicas_json, digest, size_bytes, guest_arch, checkpoint_payload_json in candidates:
                    try:
                        replicas = json.loads(replicas_json)
                        checkpoint_payload = json.loads(checkpoint_payload_json)
                    except (TypeError, json.JSONDecodeError):
                        continue
                    if (checkpoint_payload.get("vm_id") == body["source_vm_id"]
                            and body["target_worker"] in replicas and guest_arch == instance["guest_architecture"]
                            and isinstance(digest, str) and len(digest) == 64
                            and type(size_bytes) is int and 1024 * 1024 <= size_bytes <= 2 * 1024 * 1024 * 1024):
                        eligible = True
                        break
                if not eligible:
                    raise ValueError("target worker has no acknowledged replica of this checkpoint")
                command = queue.enqueue_restore(
                    request_id=body["request_id"], source_vm_id=body["source_vm_id"],
                    blob_id=body["blob_id"], image_id=body["image_id"],
                    architecture=instance["guest_architecture"], target_worker=body["target_worker"],
                    vcpus=body.get("vcpus", instance["vcpus"]),
                    memory_mb=body.get("memory_mb", instance["memory_mb"]),
                    acceleration=body.get("acceleration", instance["acceleration"]),
                    timeout_seconds=body.get("timeout_seconds", 300))
            response = json.dumps({"accepted": True, "command": command},
                                  separators=(",", ":")).encode()
            self._send(202, "application/json; charset=utf-8", response)
        except (ValueError, TypeError, KeyError, VmCommandError) as exc:
            response = json.dumps({"error": str(exc)}, separators=(",", ":")).encode()
            self._send(400, "application/json; charset=utf-8", response)
        except Exception as exc:
            response = json.dumps({"error": type(exc).__name__}, separators=(",", ":")).encode()
            self._send(500, "application/json; charset=utf-8", response)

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
    configured_token = os.environ.get("MATRIXFLOW_VM_API_TOKEN")
    Handler.vm_api_token = configured_token if configured_token and len(configured_token) >= 32 else None
    if configured_token and Handler.vm_api_token is None:
        print("VM control API disabled: MATRIXFLOW_VM_API_TOKEN must contain at least 32 characters.")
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

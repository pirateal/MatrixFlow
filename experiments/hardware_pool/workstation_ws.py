#!/usr/bin/env python3
"""Authenticated local WebSocket gateway for the MatrixFlow workstation.

This gateway is intentionally loopback-only by default. Put a TLS reverse
proxy / Cloudflare Tunnel in front of it for remote browser access; never
expose the unauthenticated worker relay or the controller shell directly.
"""
from __future__ import annotations

import argparse
import json
import os
import secrets
import threading
from pathlib import Path

from pool_manager import HardwarePool

try:
    from websockets.sync.server import serve
except ImportError as exc:  # pragma: no cover - exercised by CLI error path
    raise SystemExit("Install gateway dependency: python3 -m pip install 'websockets>=12,<16'") from exc


def _workspace(root: str) -> Path:
    path = Path(root).expanduser().resolve()
    path.mkdir(parents=True, exist_ok=True)
    return path


def _snapshot(manager: HardwarePool, workspace: Path) -> dict:
    snap = manager.snapshot()
    workers = []
    for worker in snap["workers"]:
        inv = worker.get("inventory") or {}
        cpu = inv.get("cpu") or {}
        mem = inv.get("memory") or {}
        workers.append({
            "worker_id": worker["worker_id"],
            "status": worker["status"],
            "role": worker["role"],
            "architecture": worker["architecture"],
            "capabilities": worker.get("capabilities", []),
            "cpu": {"model": cpu.get("model"), "logical_cpus": cpu.get("logical_cpus"),
                    "cache": cpu.get("cache", [])},
            "memory": {"total_bytes": mem.get("memtotal_bytes"),
                       "available_bytes": mem.get("memavailable_bytes")},
        })
    files = []
    for item in sorted(workspace.rglob("*")):
        if item.is_symlink() or not item.is_file():
            continue
        files.append({"path": item.relative_to(workspace).as_posix(),
                      "size_bytes": item.stat().st_size})
        if len(files) >= 2000:
            break
    return {
        "controller": {"hostname": os.uname().nodename, "workspace": str(workspace)},
        "pool": snap["pool"],
        "workers": workers,
        "tasks": snap["tasks"],
        "files": files,
        "recent_events": snap["recent_events"][-50:],
    }


def make_handler(manager: HardwarePool, workspace: Path, token: str):
    def handler(connection):
        try:
            connection.socket.settimeout(10)
            raw = connection.recv(timeout=10)
            auth = json.loads(raw)
            if not isinstance(auth, dict) or auth.get("type") != "authenticate":
                connection.send(json.dumps({"type": "error", "error": "authentication_required"}))
                return
            supplied = auth.get("token", "")
            if not isinstance(supplied, str) or not secrets.compare_digest(supplied, token):
                connection.send(json.dumps({"type": "error", "error": "authentication_failed"}))
                return
            connection.send(json.dumps({"type": "authenticated", "protocol": "matrixflow.workstation.v1"}))
            for raw in connection:
                try:
                    request = json.loads(raw)
                    if not isinstance(request, dict):
                        raise ValueError("request must be a JSON object")
                    request_id = request.get("id")
                    op = request.get("op")
                    if op == "ping":
                        result = {"pong": True}
                    elif op == "snapshot":
                        result = _snapshot(manager, workspace)
                    elif op == "nodes":
                        result = _snapshot(manager, workspace)["workers"]
                    elif op == "jobs":
                        result = manager.snapshot()["tasks"]
                    elif op == "files":
                        result = _snapshot(manager, workspace)["files"]
                    else:
                        raise PermissionError("unsupported operation; this gateway is read-only")
                    connection.send(json.dumps({"type": "result", "id": request_id, "data": result},
                                               separators=(",", ":")))
                except Exception as exc:
                    connection.send(json.dumps({"type": "error", "id": locals().get("request_id"),
                                                "error": type(exc).__name__,
                                                "message": str(exc)[:256},
                                               separators=(",", ":")))
        except (TimeoutError, OSError, ValueError):
            return
    return handler


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", default=os.environ.get("MATRIXFLOW_POOL_DB", "matrixflow-pool.sqlite3"))
    parser.add_argument("--workspace", default=os.environ.get("MATRIXFLOW_WORKSPACE", "./matrixflow-workspace"))
    parser.add_argument("--bind", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--token-file", default=os.environ.get("MATRIXFLOW_WS_TOKEN_FILE", "./matrixflow-ws-token"))
    args = parser.parse_args()
    if args.bind not in ("127.0.0.1", "::1", "localhost"):
        parser.error("public binds are disabled; use a TLS reverse proxy or Cloudflare Tunnel")
    token_path = Path(args.token_file).expanduser()
    if token_path.exists():
        token = token_path.read_text(encoding="utf-8").strip()
        if len(token) < 32:
            parser.error("existing token file must contain at least 32 characters")
    else:
        token = secrets.token_urlsafe(48)
        token_path.parent.mkdir(parents=True, exist_ok=True)
        token_path.write_text(token + "\n", encoding="utf-8")
        try:
            token_path.chmod(0o600)
        except OSError:
            pass
    manager = HardwarePool(args.db)
    workspace = _workspace(args.workspace)
    print(json.dumps({
        "event": "matrixflow_workstation_ws_ready",
        "url": f"ws://{args.bind}:{args.port}/ws",
        "protocol": "matrixflow.workstation.v1",
        "authentication": "first-message-token",
        "read_only": True,
        "token_file": str(token_path.resolve()),
    }), flush=True)
    with serve(make_handler(manager, workspace, token), args.bind, args.port,
               max_size=65536, ping_interval=20, ping_timeout=20):
        threading.Event().wait()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

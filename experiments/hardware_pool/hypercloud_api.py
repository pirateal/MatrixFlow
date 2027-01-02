#!/usr/bin/env python3
"""Authenticated, bounded HTTP API for the MatrixFlow HyperCloud worker pool.

The gateway shares the controller's SQLite pool database. It does not create
worker listeners, execute shell commands, expose storage credentials, or add a
second network fabric. Put it behind an authenticated Cloudflare Tunnel or
another trusted HTTPS ingress; bind to loopback by default.
"""
from __future__ import annotations

import argparse
import hmac
import json
import os
import secrets
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from pool_manager import HardwarePool

API_VERSION = "v1"
MAX_BODY = 64 * 1024
ALLOWED_CAPABILITIES = {"system.inspect", "fp4.vector_add", "mandelbrot.tile"}
MAX_ACTIVE_TASKS_PER_GATEWAY = 8
MAX_ATTEMPTS = 3


class Gateway:
    def __init__(self, database: str, token: str):
        if not isinstance(token, str) or len(token) < 32:
            raise ValueError("MATRIXFLOW_HYPERCLOUD_API_TOKEN must be at least 32 characters")
        self.pool = HardwarePool(database)
        self.token = token.encode("utf-8")
        self.lock = threading.Lock()

    def authenticate(self, supplied: str) -> bool:
        prefix = "Bearer "
        if not supplied.startswith(prefix):
            return False
        candidate = supplied[len(prefix):].encode("utf-8")
        return hmac.compare_digest(candidate, self.token)

    def resources(self) -> dict:
        snapshot = self.pool.snapshot()
        workers = []
        for worker in snapshot["workers"]:
            if worker["status"] != "online":
                continue
            inventory = worker.get("inventory", {})
            cpu = inventory.get("cpu", {})
            caches = cpu.get("cache", [])
            l3 = max((int(c.get("size_bytes", 0)) for c in caches
                      if str(c.get("level")) == "3"), default=0)
            memory = inventory.get("memory", {})
            workers.append({
                "worker_id": worker["worker_id"],
                "role": worker["role"],
                "architecture": worker["architecture"],
                "logical_cpus": cpu.get("logical_cpus"),
                "l3_cache_bytes": l3,
                "memory_total_bytes": memory.get("memtotal_bytes"),
                "capabilities": worker["capabilities"],
            })
        return {"pool": snapshot["pool"], "workers": workers,
                "tasks": snapshot["tasks"]}

    def submit(self, body: dict) -> dict:
        if not isinstance(body, dict):
            raise ValueError("request body must be a JSON object")
        capability = body.get("capability")
        if capability not in ALLOWED_CAPABILITIES:
            raise ValueError("capability is not exposed by this API")
        payload = body.get("payload", {})
        if not isinstance(payload, dict):
            raise ValueError("payload must be a JSON object")
        task_id = body.get("task_id") or str(uuid.uuid4())
        if not isinstance(task_id, str) or not 1 <= len(task_id) <= 128:
            raise ValueError("task_id must contain 1..128 characters")
        requirements = body.get("requirements", {})
        if not isinstance(requirements, dict):
            raise ValueError("requirements must be an object")
        unknown = set(requirements) - {"architecture", "min_l3_cache_bytes"}
        if unknown:
            raise ValueError("unsupported resource requirement")
        if "architecture" in requirements and requirements["architecture"] not in {"x86_64", "aarch64"}:
            raise ValueError("architecture must be x86_64 or aarch64")
        minimum = requirements.get("min_l3_cache_bytes", 0)
        if type(minimum) is not int or not 0 <= minimum <= 1024**3:
            raise ValueError("min_l3_cache_bytes must be an integer from 0 to 1 GiB")
        attempts = body.get("max_attempts", MAX_ATTEMPTS)
        if type(attempts) is not int or not 1 <= attempts <= MAX_ATTEMPTS:
            raise ValueError("max_attempts must be 1..3")

        snapshot = self.pool.snapshot()
        active = snapshot["tasks"].get("queued", 0) + snapshot["tasks"].get("leased", 0)
        if active >= MAX_ACTIVE_TASKS_PER_GATEWAY:
            raise RuntimeError("HyperCloud API task quota is full; retry after tasks finish")
        return self.pool.submit(task_id, capability, payload, requirements, attempts)

    def task(self, task_id: str) -> dict:
        return self.pool.task(task_id)


def make_handler(gateway: Gateway):
    class Handler(BaseHTTPRequestHandler):
        server_version = "MatrixFlowHyperCloud/1"
        sys_version = ""

        def log_message(self, fmt, *args):
            # Never log Authorization headers or request bodies.
            super().log_message(fmt, *args)

        def send_json(self, status: int, value: dict):
            raw = json.dumps(value, separators=(",", ":"), sort_keys=True).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(raw)

        def authorized(self) -> bool:
            if gateway.authenticate(self.headers.get("Authorization", "")):
                return True
            self.send_json(401, {"error": "unauthorized"})
            return False

        def read_body(self):
            raw_length = self.headers.get("Content-Length")
            if raw_length is None:
                raise ValueError("Content-Length is required")
            try:
                length = int(raw_length)
            except ValueError as exc:
                raise ValueError("invalid Content-Length") from exc
            if not 1 <= length <= MAX_BODY:
                raise ValueError("request body must be 1..65536 bytes")
            raw = self.rfile.read(length)
            if len(raw) != length:
                raise ValueError("incomplete request body")
            try:
                value = json.loads(raw)
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ValueError("request body must be valid JSON") from exc
            if not isinstance(value, dict):
                raise ValueError("request body must be a JSON object")
            return value

        def do_GET(self):
            path = urlparse(self.path).path
            if path == "/health":
                self.send_json(200, {"status": "ok", "service": "matrixflow-hypercloud"})
                return
            if not self.authorized():
                return
            if path == "/v1/resources":
                self.send_json(200, gateway.resources())
                return
            prefix = "/v1/tasks/"
            if path.startswith(prefix):
                task_id = path[len(prefix):]
                if not task_id or "/" in task_id:
                    self.send_json(404, {"error": "not_found"})
                    return
                try:
                    self.send_json(200, gateway.task(task_id))
                except KeyError:
                    self.send_json(404, {"error": "task_not_found"})
                return
            self.send_json(404, {"error": "not_found"})

        def do_POST(self):
            if urlparse(self.path).path != "/v1/tasks":
                self.send_json(404, {"error": "not_found"})
                return
            if not self.authorized():
                return
            try:
                task = gateway.submit(self.read_body())
                self.send_json(202, {"task_id": task["task_id"], "status": task["status"],
                                     "capability": task["capability"],
                                     "poll": "/v1/tasks/" + task["task_id"]})
            except ValueError as exc:
                self.send_json(400, {"error": "invalid_request", "message": str(exc)})
            except RuntimeError as exc:
                self.send_json(429, {"error": "quota_exceeded", "message": str(exc)})

        def do_OPTIONS(self):
            self.send_json(405, {"error": "method_not_allowed"})

    return Handler


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default=os.getenv("MATRIXFLOW_HYPERCLOUD_API_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.getenv("MATRIXFLOW_HYPERCLOUD_API_PORT", "8765")))
    parser.add_argument("--db", default=os.getenv("MATRIXFLOW_POOL_DB", "matrixflow-pool.sqlite3"))
    args = parser.parse_args()
    token = os.getenv("MATRIXFLOW_HYPERCLOUD_API_TOKEN", "")
    gateway = Gateway(args.db, token)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(gateway))
    server.daemon_threads = True
    print(json.dumps({"service": "matrixflow-hypercloud-api", "bind": args.host,
                      "port": args.port, "database": str(Path(args.db).resolve()),
                      "authentication": "bearer-token", "capabilities": sorted(ALLOWED_CAPABILITIES)},
                     sort_keys=True), flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


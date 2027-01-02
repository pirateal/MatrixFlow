#!/usr/bin/env python3
"""Narrow MatrixFlow AI gateway. No shell, host access, or workflow dispatch."""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import secrets
import sqlite3
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

DB_PATH = Path(os.environ.get("MATRIXFLOW_AI_GATEWAY_DB", "var/hypercloud/ai_gateway.sqlite3"))
IDENTITIES_PATH = Path(os.environ.get("MATRIXFLOW_AI_IDENTITIES", "var/hypercloud/ai_identities.json"))
MAX_BODY = 16 * 1024
TASK_TYPES = {
    "matrixflow.health_check": {"architectures": {"x86_64", "aarch64"}},
    "matrixflow.fp4_truth_table": {"architectures": {"x86_64", "aarch64"}},
    "matrixflow.cpu_benchmark": {"architectures": {"x86_64", "aarch64"}},
}
ID_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,63}$")


def load_identities() -> dict:
    try:
        data = json.loads(IDENTITIES_PATH.read_text())
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(data, dict):
        return {}
    valid = {}
    for identity, record in data.items():
        if (isinstance(identity, str) and ID_RE.fullmatch(identity)
                and isinstance(record, dict)
                and isinstance(record.get("token_sha256"), str)
                and re.fullmatch(r"[0-9a-f]{64}", record["token_sha256"])
                and isinstance(record.get("scopes"), list)
                and all(isinstance(scope, str) for scope in record["scopes"])
                and record.get("enabled") is True):
            valid[identity] = record
    return valid


def authenticate(header: str):
    if not header.startswith("Bearer ") or len(header) > 512:
        return None
    token = header[7:]
    if len(token) < 32:
        return None
    digest = hashlib.sha256(token.encode()).hexdigest()
    for identity, record in load_identities().items():
        if hmac.compare_digest(digest, record["token_sha256"]):
            return identity, set(record["scopes"])
    return None


def initialize_db():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DB_PATH) as db:
        db.execute("""CREATE TABLE IF NOT EXISTS tasks (
            task_id TEXT PRIMARY KEY, identity TEXT NOT NULL, task_type TEXT NOT NULL,
            architecture TEXT NOT NULL, payload_json TEXT NOT NULL,
            state TEXT NOT NULL, created_at REAL NOT NULL, updated_at REAL NOT NULL
        )""")
        db.execute("CREATE INDEX IF NOT EXISTS tasks_identity_created ON tasks(identity, created_at)")


def safe_task(row):
    return {"task_id": row[0], "task_type": row[1], "architecture": row[2],
            "payload": json.loads(row[3]), "state": row[4],
            "created_at": row[5], "updated_at": row[6]}


class Handler(BaseHTTPRequestHandler):
    server_version = "MatrixFlowAIGateway/0.1"

    def send_json(self, status, value):
        data = json.dumps(value, separators=(",", ":")).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def principal(self, scope):
        result = authenticate(self.headers.get("Authorization", ""))
        if result is None:
            self.send_json(401, {"error": "unauthorized"})
            return None
        identity, scopes = result
        if scope not in scopes:
            self.send_json(403, {"error": "insufficient_scope", "required": scope})
            return None
        return identity

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/healthz":
            self.send_json(200, {"service": "matrixflow-ai-gateway", "status": "ok"})
            return
        if path == "/v1/status":
            identity = self.principal("status:read")
            if identity is None:
                return
            self.send_json(200, {
                "product": "MatrixFlow HyperCloud",
                "gateway": "online",
                "session_model": "ephemeral-github-actions",
                "runner_fleet": "not_attached",
                "identity": identity,
                "capabilities": ["tasks:submit", "tasks:read"],
                "task_types": sorted(TASK_TYPES),
            })
            return
        match = re.fullmatch(r"/v1/tasks/([A-Za-z0-9_-]{16,64})", path)
        if match:
            identity = self.principal("tasks:read")
            if identity is None:
                return
            with sqlite3.connect(DB_PATH) as db:
                row = db.execute(
                    "SELECT task_id,task_type,architecture,payload_json,state,created_at,updated_at "
                    "FROM tasks WHERE task_id=? AND identity=?", (match.group(1), identity)
                ).fetchone()
            if row is None:
                self.send_json(404, {"error": "task_not_found"})
            else:
                self.send_json(200, safe_task(row))
            return
        self.send_json(404, {"error": "not_found"})

    def do_POST(self):
        if urlparse(self.path).path != "/v1/tasks":
            self.send_json(404, {"error": "not_found"})
            return
        identity = self.principal("tasks:submit")
        if identity is None:
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length < 2 or length > MAX_BODY:
                raise ValueError("body_size_invalid")
            body = json.loads(self.rfile.read(length))
            if not isinstance(body, dict) or set(body) != {"task_type", "architecture", "payload"}:
                raise ValueError("expected_task_type_architecture_payload")
            task_type, architecture, payload = body["task_type"], body["architecture"], body["payload"]
            if task_type not in TASK_TYPES:
                raise ValueError("task_type_not_allowed")
            if architecture not in TASK_TYPES[task_type]["architectures"]:
                raise ValueError("architecture_not_supported")
            if not isinstance(payload, dict) or len(json.dumps(payload)) > 8192:
                raise ValueError("payload_must_be_small_json_object")
            if task_type == "matrixflow.cpu_benchmark":
                if set(payload) - {"benchmark", "iterations", "size"}:
                    raise ValueError("unsupported_benchmark_fields")
                if payload.get("benchmark") not in {"fp4_truth_table", "matrix_multiply"}:
                    raise ValueError("benchmark_not_allowed")
                if not isinstance(payload.get("iterations", 1), int) or not 1 <= payload.get("iterations", 1) <= 100000:
                    raise ValueError("iterations_out_of_range")
                if not isinstance(payload.get("size", 64), int) or not 1 <= payload.get("size", 64) <= 1024:
                    raise ValueError("size_out_of_range")
            elif payload:
                raise ValueError("this_task_type_accepts_no_payload")
        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            self.send_json(400, {"error": str(exc)})
            return
        task_id = secrets.token_urlsafe(18)
        now = time.time()
        with sqlite3.connect(DB_PATH) as db:
            db.execute(
                "INSERT INTO tasks VALUES(?,?,?,?,?,'queued',?,?)",
                (task_id, identity, task_type, architecture, json.dumps(payload), now, now)
            )
        self.send_json(202, {"task_id": task_id, "state": "queued",
                             "message": "Accepted into the authenticated queue; no runner is attached yet."})

    def log_message(self, fmt, *args):
        # Avoid logging bearer headers or request bodies.
        print("%s - %s" % (self.client_address[0], fmt % args))


def main():
    initialize_db()
    host = os.environ.get("MATRIXFLOW_AI_GATEWAY_HOST", "127.0.0.1")
    port = int(os.environ.get("MATRIXFLOW_AI_GATEWAY_PORT", "8787"))
    if host not in {"127.0.0.1", "::1", "localhost"}:
        raise SystemExit("Refusing non-loopback bind: place Cloudflare Tunnel in front of loopback origin")
    ThreadingHTTPServer((host, port), Handler).serve_forever()


if __name__ == "__main__":
    main()

"""Matrix BBS task queue v0.1: leased, auditable work items over SQLite.

This module is deliberately transport-independent. The BBS HTTP API will call
these methods; workers never receive arbitrary shell execution through this API.
"""
from __future__ import annotations

import hashlib
import json
import secrets
import sqlite3
import time
from pathlib import Path


SCHEMA = """
CREATE TABLE IF NOT EXISTS tasks (
    id INTEGER PRIMARY KEY,
    project TEXT NOT NULL,
    title TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    created_by TEXT NOT NULL,
    assigned_to TEXT,
    status TEXT NOT NULL CHECK(status IN
      ('created','assigned','leased','executing','submitted','verified','completed','failed')),
    lease_token_hash TEXT,
    lease_expires_at REAL,
    attempts INTEGER NOT NULL DEFAULT 0,
    result_json TEXT,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS tasks_claim_idx
ON tasks(status, assigned_to, created_at);
"""


def _hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


class TaskQueue:
    def __init__(self, db_path: str):
        self.db_path = str(db_path)
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.executescript(SCHEMA)

    def _connect(self):
        db = sqlite3.connect(self.db_path, timeout=20, isolation_level=None)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA busy_timeout=20000")
        return db

    @staticmethod
    def _task(row):
        item = dict(row)
        item["payload"] = json.loads(item.pop("payload_json"))
        if item.get("result_json") is not None:
            item["result"] = json.loads(item.pop("result_json"))
        else:
            item.pop("result_json", None)
            item["result"] = None
        item.pop("lease_token_hash", None)
        return item

    def create(self, actor: dict, project: str, title: str, payload: dict,
               assigned_to: str | None = None) -> dict:
        if actor.get("role") != "admin" and actor.get("kind") != "human":
            raise PermissionError("TASK_CREATE_FORBIDDEN")
        project, title = str(project).strip(), str(title).strip()
        if not project or len(project) > 80 or not title or len(title) > 200:
            raise ValueError("INVALID_PROJECT_OR_TITLE")
        if not isinstance(payload, dict):
            raise ValueError("PAYLOAD_MUST_BE_OBJECT")
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        if len(encoded.encode("utf-8")) > 32768:
            raise ValueError("PAYLOAD_TOO_LARGE")
        if assigned_to is not None and (not assigned_to.strip() or len(assigned_to) > 80):
            raise ValueError("INVALID_ASSIGNEE")
        now = time.time()
        status = "assigned" if assigned_to else "created"
        with self._connect() as db:
            cur = db.execute(
                """INSERT INTO tasks(project,title,payload_json,created_by,assigned_to,status,created_at,updated_at)
                   VALUES(?,?,?,?,?,?,?,?)""",
                (project, title, encoded, actor["name"], assigned_to, status, now, now),
            )
            row = db.execute("SELECT * FROM tasks WHERE id=?", (cur.lastrowid,)).fetchone()
            return self._task(row)

    def list(self, project: str | None = None, limit: int = 50) -> list[dict]:
        limit = min(max(int(limit), 1), 100)
        with self._connect() as db:
            if project:
                rows = db.execute(
                    "SELECT * FROM tasks WHERE project=? ORDER BY id DESC LIMIT ?",
                    (project, limit),
                ).fetchall()
            else:
                rows = db.execute("SELECT * FROM tasks ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
            return [self._task(row) for row in reversed(rows)]

    def claim(self, worker: str, lease_seconds: int = 90) -> dict | None:
        worker = str(worker).strip()
        if not worker or len(worker) > 80:
            raise ValueError("INVALID_WORKER")
        lease_seconds = min(max(int(lease_seconds), 15), 600)
        now = time.time()
        token = secrets.token_urlsafe(32)
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute(
                """SELECT * FROM tasks
                   WHERE status IN ('created','assigned','leased','executing')
                     AND (assigned_to IS NULL OR assigned_to=?)
                     AND (status IN ('created','assigned') OR lease_expires_at IS NULL OR lease_expires_at<?)
                   ORDER BY CASE status WHEN 'assigned' THEN 0 WHEN 'created' THEN 1 ELSE 2 END, id
                   LIMIT 1""",
                (worker, now),
            ).fetchone()
            if row is None:
                db.commit()
                return None
            db.execute(
                """UPDATE tasks SET status='leased',assigned_to=?,lease_token_hash=?,
                   lease_expires_at=?,attempts=attempts+1,updated_at=? WHERE id=?""",
                (worker, _hash(token), now + lease_seconds, now, row["id"]),
            )
            claimed = db.execute("SELECT * FROM tasks WHERE id=?", (row["id"],)).fetchone()
            db.commit()
            result = self._task(claimed)
            result["lease_token"] = token
            return result

    def _leased(self, db, task_id: int, token: str):
        row = db.execute("SELECT * FROM tasks WHERE id=?", (int(task_id),)).fetchone()
        if not row:
            raise KeyError("TASK_NOT_FOUND")
        if row["status"] not in ("leased", "executing") or not row["lease_token_hash"]:
            raise PermissionError("LEASE_NOT_ACTIVE")
        if row["lease_expires_at"] is None or row["lease_expires_at"] < time.time():
            raise PermissionError("LEASE_EXPIRED")
        if not secrets.compare_digest(row["lease_token_hash"], _hash(token)):
            raise PermissionError("INVALID_LEASE_TOKEN")
        return row

    def heartbeat(self, task_id: int, token: str, lease_seconds: int = 90) -> dict:
        lease_seconds = min(max(int(lease_seconds), 15), 600)
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = self._leased(db, task_id, token)
            now = time.time()
            db.execute("UPDATE tasks SET status='executing',lease_expires_at=?,updated_at=? WHERE id=?",
                       (now + lease_seconds, now, task_id))
            result = self._task(db.execute("SELECT * FROM tasks WHERE id=?", (task_id,)).fetchone())
            db.commit()
            return result

    def submit(self, task_id: int, token: str, result: dict) -> dict:
        if not isinstance(result, dict):
            raise ValueError("RESULT_MUST_BE_OBJECT")
        encoded = json.dumps(result, sort_keys=True, separators=(",", ":"))
        if len(encoded.encode("utf-8")) > 32768:
            raise ValueError("RESULT_TOO_LARGE")
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            self._leased(db, task_id, token)
            now = time.time()
            db.execute(
                """UPDATE tasks SET status='submitted',result_json=?,lease_token_hash=NULL,
                   lease_expires_at=NULL,updated_at=? WHERE id=?""",
                (encoded, now, task_id),
            )
            item = self._task(db.execute("SELECT * FROM tasks WHERE id=?", (task_id,)).fetchone())
            db.commit()
            return item

    def verify(self, actor: dict, task_id: int, accepted: bool) -> dict:
        if actor.get("role") != "admin":
            raise PermissionError("TASK_VERIFY_FORBIDDEN")
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT * FROM tasks WHERE id=?", (int(task_id),)).fetchone()
            if not row:
                raise KeyError("TASK_NOT_FOUND")
            if row["status"] != "submitted":
                raise ValueError("TASK_NOT_SUBMITTED")
            status = "completed" if accepted else "failed"
            now = time.time()
            db.execute("UPDATE tasks SET status=?,updated_at=? WHERE id=?", (status, now, task_id))
            item = self._task(db.execute("SELECT * FROM tasks WHERE id=?", (task_id,)).fetchone())
            db.commit()
            return item

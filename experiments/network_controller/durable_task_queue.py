#!/usr/bin/env python3
"""SQLite-backed durable task queue for MatrixFlow worker fleets.

This module is deliberately transport-neutral. The existing MFC1 reverse
controller can carry its task envelopes and results; this file supplies the
durable claim/lease/retry state underneath that transport.

Delivery is at-least-once. Workers must use task_id as an idempotency key and
must present the current lease token when heartbeating, completing or failing
a task. SQLite transactions serialize claims across threads and processes.
"""
from __future__ import annotations

import hashlib
import re
import secrets
import sqlite3
import time
from pathlib import Path
from typing import Any

DEFAULT_MAX_PAYLOAD_BYTES = 4 * 1024 * 1024
_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$")


class TaskConflictError(ValueError):
    """A task ID was reused with different immutable task contents."""


class TaskLeaseError(RuntimeError):
    """The worker no longer owns a live lease for the task."""


class DurableTaskQueue:
    """File-backed SQLite queue with leases, heartbeats, retries and results."""

    def __init__(
        self,
        database_path: str | Path,
        *,
        max_payload_bytes: int = DEFAULT_MAX_PAYLOAD_BYTES,
        busy_timeout_ms: int = 15000,
    ) -> None:
        if not isinstance(max_payload_bytes, int) or max_payload_bytes < 1:
            raise ValueError("max_payload_bytes must be a positive integer")
        if not isinstance(busy_timeout_ms, int) or busy_timeout_ms < 1:
            raise ValueError("busy_timeout_ms must be a positive integer")

        raw_path = str(database_path)
        if raw_path == ":memory:":
            raise ValueError("use a file-backed database so state survives reconnects")
        self.database_path = Path(database_path).expanduser().resolve()
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self.max_payload_bytes = max_payload_bytes
        self.busy_timeout_ms = busy_timeout_ms
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(
            str(self.database_path),
            timeout=self.busy_timeout_ms / 1000.0,
            isolation_level=None,
        )
        connection.row_factory = sqlite3.Row
        connection.execute(f"PRAGMA busy_timeout = {self.busy_timeout_ms}")
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA synchronous = FULL")
        return connection

    def _initialize(self) -> None:
        connection = self._connect()
        try:
            connection.execute("PRAGMA journal_mode = WAL")
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS tasks (
                    task_id TEXT PRIMARY KEY,
                    queue_name TEXT NOT NULL,
                    task_type TEXT NOT NULL,
                    payload BLOB NOT NULL,
                    payload_sha256 TEXT NOT NULL,
                    status TEXT NOT NULL CHECK (
                        status IN ('queued', 'leased', 'succeeded', 'failed')
                    ),
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    available_at REAL NOT NULL,
                    lease_owner TEXT,
                    lease_token TEXT,
                    lease_expires_at REAL,
                    attempts INTEGER NOT NULL DEFAULT 0,
                    max_attempts INTEGER NOT NULL,
                    last_error TEXT,
                    completed_by TEXT,
                    result BLOB,
                    result_sha256 TEXT,
                    completed_at REAL
                )
                """
            )
            # Migrate databases created before worker attribution was added.
            task_columns = {
                row["name"] for row in connection.execute("PRAGMA table_info(tasks)")
            }
            if "completed_by" not in task_columns:
                connection.execute("ALTER TABLE tasks ADD COLUMN completed_by TEXT")
            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_tasks_claim
                ON tasks(queue_name, status, available_at, created_at)
                """
            )
            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_tasks_lease_expiry
                ON tasks(status, lease_expires_at)
                """
            )
            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_tasks_status_updated
                ON tasks(status, updated_at)
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS compute_gates (
                    gate_name TEXT PRIMARY KEY,
                    state TEXT NOT NULL,
                    updated_at REAL NOT NULL
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS compute_gate_acks (
                    gate_name TEXT NOT NULL,
                    worker_id TEXT NOT NULL,
                    value TEXT NOT NULL,
                    updated_at REAL NOT NULL,
                    PRIMARY KEY (gate_name, worker_id),
                    FOREIGN KEY (gate_name) REFERENCES compute_gates(gate_name)
                        ON DELETE CASCADE
                )
                """
            )
        finally:
            connection.close()

    @staticmethod
    def _validate_id(value: str, label: str) -> None:
        if not isinstance(value, str) or not _ID_PATTERN.fullmatch(value):
            raise ValueError(f"{label} must be 1-128 safe identifier characters")

    @staticmethod
    def _now(value: float | None) -> float:
        if value is None:
            return time.time()
        result = float(value)
        if result < 0:
            raise ValueError("time value must be non-negative")
        return result

    def enqueue(
        self,
        task_id: str,
        payload: bytes,
        *,
        queue_name: str = "default",
        task_type: str = "matrixflow.compute",
        max_attempts: int = 3,
        available_at: float | None = None,
        now: float | None = None,
    ) -> dict[str, Any]:
        """Insert a task, or report an identical duplicate without re-queueing."""
        self._validate_id(task_id, "task_id")
        self._validate_id(queue_name, "queue_name")
        self._validate_id(task_type, "task_type")
        if not isinstance(payload, bytes):
            raise TypeError("payload must be bytes")
        if len(payload) > self.max_payload_bytes:
            raise ValueError("payload exceeds configured maximum")
        if not isinstance(max_attempts, int) or max_attempts < 1:
            raise ValueError("max_attempts must be a positive integer")

        timestamp = self._now(now)
        ready_time = timestamp if available_at is None else self._now(available_at)
        digest = hashlib.sha256(payload).hexdigest()
        connection = self._connect()
        try:
            connection.execute("BEGIN IMMEDIATE")
            cursor = connection.execute(
                """
                INSERT OR IGNORE INTO tasks (
                    task_id, queue_name, task_type, payload, payload_sha256,
                    status, created_at, updated_at, available_at, attempts,
                    max_attempts
                ) VALUES (?, ?, ?, ?, ?, 'queued', ?, ?, ?, 0, ?)
                """,
                (
                    task_id, queue_name, task_type, sqlite3.Binary(payload),
                    digest, timestamp, timestamp, ready_time, max_attempts,
                ),
            )
            row = connection.execute(
                "SELECT task_id, queue_name, task_type, payload_sha256, max_attempts "
                "FROM tasks WHERE task_id = ?",
                (task_id,),
            ).fetchone()
            if row is None:
                raise RuntimeError("task insert did not produce a row")
            identical = (
                row["queue_name"] == queue_name
                and row["task_type"] == task_type
                and row["payload_sha256"] == digest
                and row["max_attempts"] == max_attempts
            )
            if not identical:
                raise TaskConflictError(
                    f"task_id {task_id!r} already exists with different contents"
                )
            connection.commit()
            return {
                "created": cursor.rowcount == 1,
                "task_id": task_id,
                "payload_sha256": digest,
            }
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    @staticmethod
    def _expire_leases(connection: sqlite3.Connection, now: float) -> dict[str, int]:
        failed = connection.execute(
            """
            UPDATE tasks
            SET status = 'failed',
                lease_owner = NULL,
                lease_token = NULL,
                lease_expires_at = NULL,
                last_error = COALESCE(last_error, 'lease expired; retry limit exhausted'),
                updated_at = ?
            WHERE status = 'leased'
              AND lease_expires_at <= ?
              AND attempts >= max_attempts
            """,
            (now, now),
        ).rowcount
        requeued = connection.execute(
            """
            UPDATE tasks
            SET status = 'queued',
                lease_owner = NULL,
                lease_token = NULL,
                lease_expires_at = NULL,
                available_at = ?,
                last_error = COALESCE(last_error, 'lease expired; task requeued'),
                updated_at = ?
            WHERE status = 'leased'
              AND lease_expires_at <= ?
              AND attempts < max_attempts
            """,
            (now, now, now),
        ).rowcount
        return {"requeued": requeued, "failed": failed}

    def recover_expired_leases(self, *, now: float | None = None) -> dict[str, int]:
        """Requeue abandoned work and fail tasks that exhausted their attempts."""
        timestamp = self._now(now)
        connection = self._connect()
        try:
            connection.execute("BEGIN IMMEDIATE")
            recovered = self._expire_leases(connection, timestamp)
            connection.commit()
            return recovered
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def claim(
        self,
        worker_id: str,
        *,
        queue_name: str = "default",
        lease_seconds: float = 60.0,
        now: float | None = None,
    ) -> dict[str, Any] | None:
        """Atomically claim the oldest ready task and issue a fresh fencing token."""
        self._validate_id(worker_id, "worker_id")
        self._validate_id(queue_name, "queue_name")
        duration = float(lease_seconds)
        if duration <= 0:
            raise ValueError("lease_seconds must be positive")
        timestamp = self._now(now)
        token = secrets.token_urlsafe(32)

        connection = self._connect()
        try:
            connection.execute("BEGIN IMMEDIATE")
            self._expire_leases(connection, timestamp)
            row = connection.execute(
                """
                SELECT task_id
                FROM tasks
                WHERE queue_name = ?
                  AND status = 'queued'
                  AND available_at <= ?
                  AND attempts < max_attempts
                ORDER BY created_at ASC, task_id ASC
                LIMIT 1
                """,
                (queue_name, timestamp),
            ).fetchone()
            if row is None:
                connection.commit()
                return None

            task_id = row["task_id"]
            expires = timestamp + duration
            changed = connection.execute(
                """
                UPDATE tasks
                SET status = 'leased',
                    lease_owner = ?,
                    lease_token = ?,
                    lease_expires_at = ?,
                    attempts = attempts + 1,
                    updated_at = ?
                WHERE task_id = ? AND status = 'queued'
                """,
                (worker_id, token, expires, timestamp, task_id),
            ).rowcount
            if changed != 1:
                raise RuntimeError("task claim lost despite serialized transaction")
            claimed = connection.execute(
                "SELECT * FROM tasks WHERE task_id = ?", (task_id,)
            ).fetchone()
            connection.commit()
            result = dict(claimed)
            result["payload"] = bytes(result["payload"])
            result["lease_token"] = token
            return result
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def heartbeat(
        self,
        task_id: str,
        worker_id: str,
        lease_token: str,
        *,
        lease_seconds: float = 60.0,
        now: float | None = None,
    ) -> float:
        """Extend a live lease. Raises TaskLeaseError for stale or foreign owners."""
        self._validate_id(task_id, "task_id")
        self._validate_id(worker_id, "worker_id")
        if not isinstance(lease_token, str) or not lease_token:
            raise ValueError("lease_token is required")
        duration = float(lease_seconds)
        if duration <= 0:
            raise ValueError("lease_seconds must be positive")
        timestamp = self._now(now)
        expires = timestamp + duration

        connection = self._connect()
        try:
            connection.execute("BEGIN IMMEDIATE")
            changed = connection.execute(
                """
                UPDATE tasks
                SET lease_expires_at = ?, updated_at = ?
                WHERE task_id = ?
                  AND status = 'leased'
                  AND lease_owner = ?
                  AND lease_token = ?
                  AND lease_expires_at > ?
                """,
                (expires, timestamp, task_id, worker_id, lease_token, timestamp),
            ).rowcount
            if changed != 1:
                raise TaskLeaseError(f"worker {worker_id!r} does not own a live lease for {task_id!r}")
            connection.commit()
            return expires
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def complete(
        self,
        task_id: str,
        worker_id: str,
        lease_token: str,
        result: bytes,
        *,
        now: float | None = None,
    ) -> dict[str, Any]:
        """Commit a result only when the caller still owns the unexpired lease."""
        self._validate_id(task_id, "task_id")
        self._validate_id(worker_id, "worker_id")
        if not isinstance(lease_token, str) or not lease_token:
            raise ValueError("lease_token is required")
        if not isinstance(result, bytes):
            raise TypeError("result must be bytes")
        if len(result) > self.max_payload_bytes:
            raise ValueError("result exceeds configured maximum")
        timestamp = self._now(now)
        digest = hashlib.sha256(result).hexdigest()

        connection = self._connect()
        try:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT status, result_sha256 FROM tasks WHERE task_id = ?",
                (task_id,),
            ).fetchone()
            if row is None:
                raise KeyError(task_id)
            if row["status"] == "succeeded":
                if row["result_sha256"] == digest:
                    connection.commit()
                    return {"completed": False, "duplicate": True, "result_sha256": digest}
                raise TaskConflictError("task already completed with a different result")
            changed = connection.execute(
                """
                UPDATE tasks
                SET status = 'succeeded',
                    result = ?,
                    result_sha256 = ?,
                    completed_by = ?,
                    completed_at = ?,
                    updated_at = ?,
                    lease_owner = NULL,
                    lease_token = NULL,
                    lease_expires_at = NULL,
                    last_error = NULL
                WHERE task_id = ?
                  AND status = 'leased'
                  AND lease_owner = ?
                  AND lease_token = ?
                  AND lease_expires_at > ?
                """,
                (
                    sqlite3.Binary(result), digest, worker_id, timestamp, timestamp,
                    task_id, worker_id, lease_token, timestamp,
                ),
            ).rowcount
            if changed != 1:
                raise TaskLeaseError(f"worker {worker_id!r} does not own a live lease for {task_id!r}")
            connection.commit()
            return {"completed": True, "duplicate": False, "result_sha256": digest}
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def fail(
        self,
        task_id: str,
        worker_id: str,
        lease_token: str,
        error: str,
        *,
        retry_delay_seconds: float = 0.0,
        now: float | None = None,
    ) -> str:
        """Release a failed task for retry, or mark it failed at its attempt limit."""
        self._validate_id(task_id, "task_id")
        self._validate_id(worker_id, "worker_id")
        if not isinstance(lease_token, str) or not lease_token:
            raise ValueError("lease_token is required")
        if not isinstance(error, str) or not error.strip():
            raise ValueError("error must be a non-empty string")
        delay = float(retry_delay_seconds)
        if delay < 0:
            raise ValueError("retry_delay_seconds cannot be negative")
        timestamp = self._now(now)

        connection = self._connect()
        try:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT attempts, max_attempts FROM tasks WHERE task_id = ?",
                (task_id,),
            ).fetchone()
            if row is None:
                raise KeyError(task_id)
            next_state = "failed" if row["attempts"] >= row["max_attempts"] else "queued"
            changed = connection.execute(
                """
                UPDATE tasks
                SET status = ?,
                    available_at = ?,
                    updated_at = ?,
                    lease_owner = NULL,
                    lease_token = NULL,
                    lease_expires_at = NULL,
                    last_error = ?
                WHERE task_id = ?
                  AND status = 'leased'
                  AND lease_owner = ?
                  AND lease_token = ?
                  AND lease_expires_at > ?
                """,
                (
                    next_state, timestamp + delay, timestamp, error[:2048],
                    task_id, worker_id, lease_token, timestamp,
                ),
            ).rowcount
            if changed != 1:
                raise TaskLeaseError(f"worker {worker_id!r} does not own a live lease for {task_id!r}")
            connection.commit()
            return next_state
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def get(self, task_id: str) -> dict[str, Any] | None:
        """Read task state and payload/result digests, but never expose lease tokens."""
        self._validate_id(task_id, "task_id")
        connection = self._connect()
        try:
            row = connection.execute(
                "SELECT * FROM tasks WHERE task_id = ?", (task_id,)
            ).fetchone()
            if row is None:
                return None
            result = dict(row)
            result.pop("lease_token", None)
            result["payload"] = bytes(result["payload"])
            if result["result"] is not None:
                result["result"] = bytes(result["result"])
            return result
        finally:
            connection.close()

    def stats(self, *, queue_name: str | None = None) -> dict[str, Any]:
        """Return aggregate counts suitable for a controller health endpoint."""
        connection = self._connect()
        try:
            if queue_name is None:
                rows = connection.execute(
                    "SELECT status, COUNT(*) AS count FROM tasks GROUP BY status"
                ).fetchall()
                total = connection.execute("SELECT COUNT(*) FROM tasks").fetchone()[0]
            else:
                self._validate_id(queue_name, "queue_name")
                rows = connection.execute(
                    "SELECT status, COUNT(*) AS count FROM tasks "
                    "WHERE queue_name = ? GROUP BY status",
                    (queue_name,),
                ).fetchall()
                total = connection.execute(
                    "SELECT COUNT(*) FROM tasks WHERE queue_name = ?", (queue_name,)
                ).fetchone()[0]
            counts = {name: 0 for name in ("queued", "leased", "succeeded", "failed")}
            counts.update({row["status"]: row["count"] for row in rows})
            return {"total": total, **counts}
        finally:
            connection.close()


    def set_gate(
        self, gate_name: str, state: str, *, now: float | None = None
    ) -> dict[str, Any]:
        """Persist a coordinator-controlled phase gate."""
        self._validate_id(gate_name, "gate_name")
        self._validate_id(state, "gate_state")
        timestamp = self._now(now)
        connection = self._connect()
        try:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute(
                """
                INSERT INTO compute_gates(gate_name, state, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(gate_name) DO UPDATE SET
                    state = excluded.state,
                    updated_at = excluded.updated_at
                """,
                (gate_name, state, timestamp),
            )
            connection.commit()
            return {"gate_name": gate_name, "state": state, "updated_at": timestamp}
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def get_gate(self, gate_name: str) -> dict[str, Any]:
        """Read a phase gate and the workers that acknowledged it."""
        self._validate_id(gate_name, "gate_name")
        connection = self._connect()
        try:
            gate = connection.execute(
                "SELECT gate_name, state, updated_at FROM compute_gates WHERE gate_name = ?",
                (gate_name,),
            ).fetchone()
            acknowledgements = connection.execute(
                """
                SELECT worker_id, value, updated_at
                FROM compute_gate_acks WHERE gate_name = ?
                ORDER BY worker_id
                """,
                (gate_name,),
            ).fetchall()
            if gate is None:
                return {
                    "gate_name": gate_name,
                    "state": "pending",
                    "updated_at": None,
                    "acknowledgements": {},
                }
            return {
                "gate_name": gate["gate_name"],
                "state": gate["state"],
                "updated_at": gate["updated_at"],
                "acknowledgements": {
                    row["worker_id"]: {
                        "value": row["value"],
                        "updated_at": row["updated_at"],
                    }
                    for row in acknowledgements
                },
            }
        finally:
            connection.close()

    def acknowledge_gate(
        self,
        gate_name: str,
        worker_id: str,
        value: str,
        *,
        now: float | None = None,
    ) -> dict[str, Any]:
        """Record one worker's latest acknowledgement for a durable phase gate."""
        self._validate_id(gate_name, "gate_name")
        self._validate_id(worker_id, "worker_id")
        self._validate_id(value, "ack_value")
        timestamp = self._now(now)
        connection = self._connect()
        try:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute(
                """
                INSERT INTO compute_gates(gate_name, state, updated_at)
                VALUES (?, 'pending', ?)
                ON CONFLICT(gate_name) DO NOTHING
                """,
                (gate_name, timestamp),
            )
            connection.execute(
                """
                INSERT INTO compute_gate_acks(gate_name, worker_id, value, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(gate_name, worker_id) DO UPDATE SET
                    value = excluded.value,
                    updated_at = excluded.updated_at
                """,
                (gate_name, worker_id, value, timestamp),
            )
            connection.commit()
            return {
                "gate_name": gate_name,
                "worker_id": worker_id,
                "value": value,
                "updated_at": timestamp,
            }
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

#!/usr/bin/env python3
"""SQLite-backed durable MFC1 mailbox queue.

Delivery is at-least-once. The recipient ACK is the only operation that retires
an accepted message. Expired delivery leases make an unacknowledged message
eligible for redelivery after a controller restart.
"""
from __future__ import annotations

import hashlib
import re
import secrets
import sqlite3
import time
from pathlib import Path
from typing import Any

_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$")


class MessageConflictError(ValueError):
    """A sender reused a message ID with different immutable contents."""


class MessageQueueFull(RuntimeError):
    """The recipient's bounded durable mailbox is full."""


class DurableMessageQueue:
    def __init__(
        self,
        database_path: str | Path,
        *,
        max_queue_depth: int = 128,
        max_frame_bytes: int = 1024 * 1024,
        delivery_lease_seconds: float = 30.0,
        message_ttl_seconds: float = 86400.0,
        busy_timeout_ms: int = 15000,
    ) -> None:
        if str(database_path) == ":memory:":
            raise ValueError("a file-backed database is required for durable messages")
        if max_queue_depth < 1 or max_frame_bytes < 1:
            raise ValueError("queue depth and frame limit must be positive")
        if delivery_lease_seconds <= 0 or message_ttl_seconds <= 0:
            raise ValueError("lease and TTL durations must be positive")
        self.path = Path(database_path).expanduser().resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.max_queue_depth = int(max_queue_depth)
        self.max_frame_bytes = int(max_frame_bytes)
        self.delivery_lease_seconds = float(delivery_lease_seconds)
        self.message_ttl_seconds = float(message_ttl_seconds)
        self.busy_timeout_ms = int(busy_timeout_ms)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(
            str(self.path), timeout=self.busy_timeout_ms / 1000, isolation_level=None
        )
        db.row_factory = sqlite3.Row
        db.execute(f"PRAGMA busy_timeout={self.busy_timeout_ms}")
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("PRAGMA synchronous=FULL")
        return db

    def _initialize(self) -> None:
        db = self._connect()
        try:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript("""
                CREATE TABLE IF NOT EXISTS mailbox_sequences (
                    recipient TEXT PRIMARY KEY,
                    next_sequence INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS mailbox_messages (
                    sender TEXT NOT NULL,
                    message_id TEXT NOT NULL,
                    recipient TEXT NOT NULL,
                    sequence INTEGER NOT NULL,
                    frame BLOB NOT NULL,
                    frame_sha256 TEXT NOT NULL,
                    status TEXT NOT NULL CHECK (
                        status IN ('queued', 'inflight', 'acked', 'expired')
                    ),
                    created_at REAL NOT NULL,
                    expires_at REAL NOT NULL,
                    lease_until REAL,
                    attempts INTEGER NOT NULL DEFAULT 0,
                    acked_at REAL,
                    PRIMARY KEY (sender, message_id),
                    UNIQUE (recipient, sequence)
                );
                CREATE INDEX IF NOT EXISTS idx_mailbox_delivery
                ON mailbox_messages(recipient, status, sequence);
                CREATE UNIQUE INDEX IF NOT EXISTS idx_mailbox_global_message_id
                ON mailbox_messages(message_id);
                CREATE INDEX IF NOT EXISTS idx_mailbox_expiry
                ON mailbox_messages(status, expires_at, lease_until);
            """)
        finally:
            db.close()

    @staticmethod
    def _validate_id(value: str, name: str) -> None:
        if not isinstance(value, str) or not _ID.fullmatch(value):
            raise ValueError(f"{name} must be a safe 1-128 character identifier")

    def enqueue(
        self, sender: str, recipient: str, message_id: str, frame: bytes,
        *, now: float | None = None,
    ) -> dict[str, Any]:
        self._validate_id(sender, "sender")
        self._validate_id(recipient, "recipient")
        self._validate_id(message_id, "message_id")
        if not isinstance(frame, bytes):
            raise TypeError("frame must be bytes")
        if not frame or len(frame) > self.max_frame_bytes:
            raise ValueError("frame is empty or exceeds configured maximum")
        timestamp = time.time() if now is None else float(now)
        digest = hashlib.sha256(frame).hexdigest()
        db = self._connect()
        try:
            db.execute("BEGIN IMMEDIATE")
            old = db.execute(
                "SELECT recipient, frame_sha256 FROM mailbox_messages "
                "WHERE sender=? AND message_id=?", (sender, message_id)
            ).fetchone()
            if old:
                if old["recipient"] != recipient or old["frame_sha256"] != digest:
                    raise MessageConflictError("message ID already exists with different contents")
                db.commit()
                return {"created": False, "message_id": message_id,
                        "frame_sha256": digest}
            count = db.execute(
                "SELECT COUNT(*) AS n FROM mailbox_messages "
                "WHERE recipient=? AND status IN ('queued','inflight') AND expires_at>?",
                (recipient, timestamp),
            ).fetchone()["n"]
            if count >= self.max_queue_depth:
                raise MessageQueueFull("recipient mailbox is full")
            db.execute(
                "INSERT OR IGNORE INTO mailbox_sequences(recipient,next_sequence) VALUES(?,1)",
                (recipient,),
            )
            sequence = db.execute(
                "SELECT next_sequence FROM mailbox_sequences WHERE recipient=?",
                (recipient,),
            ).fetchone()["next_sequence"]
            db.execute(
                "UPDATE mailbox_sequences SET next_sequence=? WHERE recipient=?",
                (sequence + 1, recipient),
            )
            db.execute(
                """INSERT INTO mailbox_messages
                (sender,message_id,recipient,sequence,frame,frame_sha256,status,
                 created_at,expires_at)
                VALUES(?,?,?,?,?,?,'queued',?,?)""",
                (sender, message_id, recipient, sequence, sqlite3.Binary(frame),
                 digest, timestamp, timestamp + self.message_ttl_seconds),
            )
            db.commit()
            return {"created": True, "message_id": message_id,
                    "sequence": sequence, "frame_sha256": digest}
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

    def poll(
        self, recipient: str, *, now: float | None = None,
        lease_seconds: float | None = None,
    ) -> dict[str, Any] | None:
        self._validate_id(recipient, "recipient")
        timestamp = time.time() if now is None else float(now)
        lease = self.delivery_lease_seconds if lease_seconds is None else float(lease_seconds)
        if lease <= 0:
            raise ValueError("lease_seconds must be positive")
        db = self._connect()
        try:
            db.execute("BEGIN IMMEDIATE")
            db.execute(
                """UPDATE mailbox_messages SET status='expired'
                WHERE recipient=? AND status IN ('queued','inflight') AND expires_at<=?""",
                (recipient, timestamp),
            )
            db.execute(
                """UPDATE mailbox_messages SET status='queued', lease_until=NULL
                WHERE recipient=? AND status='inflight' AND lease_until<=?
                  AND expires_at>?""",
                (recipient, timestamp, timestamp),
            )
            row = db.execute(
                """SELECT * FROM mailbox_messages
                WHERE recipient=? AND status='inflight' AND lease_until>?
                ORDER BY sequence LIMIT 1""", (recipient, timestamp)
            ).fetchone()
            if row is None:
                row = db.execute(
                    """SELECT * FROM mailbox_messages
                    WHERE recipient=? AND status='queued' AND expires_at>?
                    ORDER BY sequence LIMIT 1""", (recipient, timestamp)
                ).fetchone()
                if row is None:
                    db.commit()
                    return None
                db.execute(
                    """UPDATE mailbox_messages SET status='inflight',
                    lease_until=?, attempts=attempts+1
                    WHERE sender=? AND message_id=? AND status='queued'""",
                    (timestamp + lease, row["sender"], row["message_id"]),
                )
                row = db.execute(
                    "SELECT * FROM mailbox_messages WHERE sender=? AND message_id=?",
                    (row["sender"], row["message_id"]),
                ).fetchone()
            db.commit()
            result = dict(row)
            result["frame"] = bytes(result["frame"])
            return result
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

    def acknowledge(
        self, recipient: str, message_id: str, *, now: float | None = None,
    ) -> dict[str, Any]:
        self._validate_id(recipient, "recipient")
        self._validate_id(message_id, "message_id")
        timestamp = time.time() if now is None else float(now)
        db = self._connect()
        try:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute(
                "SELECT recipient,status FROM mailbox_messages WHERE message_id=? "
                "AND recipient=? ORDER BY created_at LIMIT 1",
                (message_id, recipient),
            ).fetchone()
            if row is None:
                # Message IDs are sender-scoped; reject ambiguous or foreign ACKs.
                matches = db.execute(
                    "SELECT COUNT(*) AS n FROM mailbox_messages WHERE message_id=?",
                    (message_id,),
                ).fetchone()["n"]
                if matches:
                    raise PermissionError("message does not belong to this recipient")
                raise KeyError("message not found")
            if row["status"] == "acked":
                db.commit()
                return {"acked": True, "duplicate": True}
            if row["status"] == "expired":
                raise ValueError("message has expired")
            db.execute(
                """UPDATE mailbox_messages SET status='acked', acked_at=?,
                lease_until=NULL WHERE recipient=? AND message_id=?""",
                (timestamp, recipient, message_id),
            )
            db.commit()
            return {"acked": True, "duplicate": False}
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

    def stats(self, *, now: float | None = None) -> dict[str, int]:
        timestamp = time.time() if now is None else float(now)
        db = self._connect()
        try:
            db.execute(
                """UPDATE mailbox_messages SET status='expired'
                WHERE status IN ('queued','inflight') AND expires_at<=?""",
                (timestamp,),
            )
            rows = db.execute(
                "SELECT status,COUNT(*) AS n FROM mailbox_messages GROUP BY status"
            ).fetchall()
            counts = {row["status"]: row["n"] for row in rows}
            return {key: int(counts.get(key, 0))
                    for key in ("queued", "inflight", "acked", "expired")}
        finally:
            db.close()

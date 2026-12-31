"""Single-authority controller lease/fencing primitive.

The SQLite database for this authority must live on the independent witness host's
persistent local disk and be accessed only by that host's service. It is NOT a
shared SQLite file for controllers on different machines.
"""
from __future__ import annotations

import hashlib
import secrets
import sqlite3
import time
from pathlib import Path


SCHEMA = """
CREATE TABLE IF NOT EXISTS controller_authority (
    singleton INTEGER PRIMARY KEY CHECK(singleton = 1),
    owner_id TEXT,
    epoch INTEGER NOT NULL,
    token_hash TEXT,
    expires_at REAL NOT NULL
);
INSERT OR IGNORE INTO controller_authority(singleton, owner_id, epoch, token_hash, expires_at)
VALUES(1, NULL, 0, NULL, 0);
"""


def _hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


class WitnessAuthority:
    """Transactional lease authority intended to run on a third witness host."""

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

    def claim(self, owner_id: str, lease_seconds: int = 15) -> dict:
        owner_id = str(owner_id).strip()
        if not owner_id or len(owner_id) > 128:
            raise ValueError("INVALID_CONTROLLER_ID")
        lease_seconds = min(max(int(lease_seconds), 5), 120)
        now = time.time()
        token = secrets.token_urlsafe(32)
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute(
                "SELECT owner_id, epoch, token_hash, expires_at "
                "FROM controller_authority WHERE singleton=1"
            ).fetchone()
            if row["owner_id"] and row["expires_at"] > now and row["owner_id"] != owner_id:
                db.rollback()
                raise PermissionError("CONTROLLER_LEASE_HELD")
            if row["owner_id"] == owner_id and row["expires_at"] > now:
                db.rollback()
                raise PermissionError("CONTROLLER_ALREADY_OWNS_LEASE")
            epoch = int(row["epoch"]) + 1
            expires_at = now + lease_seconds
            db.execute(
                "UPDATE controller_authority SET owner_id=?, epoch=?, token_hash=?, expires_at=? "
                "WHERE singleton=1",
                (owner_id, epoch, _hash(token), expires_at),
            )
            db.commit()
        return {"owner_id": owner_id, "epoch": epoch, "lease_token": token,
                "expires_at": expires_at}

    def renew(self, owner_id: str, epoch: int, token: str,
              lease_seconds: int = 15) -> dict:
        lease_seconds = min(max(int(lease_seconds), 5), 120)
        now = time.time()
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute(
                "SELECT owner_id, epoch, token_hash, expires_at "
                "FROM controller_authority WHERE singleton=1"
            ).fetchone()
            if (row["owner_id"] != owner_id or row["epoch"] != int(epoch)
                    or row["expires_at"] <= now or not row["token_hash"]
                    or not secrets.compare_digest(row["token_hash"], _hash(token))):
                db.rollback()
                raise PermissionError("CONTROLLER_LEASE_FENCED")
            expires_at = now + lease_seconds
            db.execute("UPDATE controller_authority SET expires_at=? WHERE singleton=1",
                       (expires_at,))
            db.commit()
        return {"owner_id": owner_id, "epoch": int(epoch), "expires_at": expires_at}

    def validate(self, owner_id: str, epoch: int, token: str) -> bool:
        now = time.time()
        with self._connect() as db:
            row = db.execute(
                "SELECT owner_id, epoch, token_hash, expires_at "
                "FROM controller_authority WHERE singleton=1"
            ).fetchone()
        return bool(
            row and row["owner_id"] == owner_id and row["epoch"] == int(epoch)
            and row["expires_at"] > now and row["token_hash"]
            and secrets.compare_digest(row["token_hash"], _hash(token))
        )

    def status(self) -> dict:
        with self._connect() as db:
            row = db.execute(
                "SELECT owner_id, epoch, expires_at FROM controller_authority "
                "WHERE singleton=1"
            ).fetchone()
        active = bool(row["owner_id"] and row["expires_at"] > time.time())
        return {"owner_id": row["owner_id"] if active else None,
                "epoch": row["epoch"], "expires_at": row["expires_at"],
                "active": active}

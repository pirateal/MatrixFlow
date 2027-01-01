#!/usr/bin/env python3
"""Provider-neutral infrastructure fencing receipt contract.

This module records and validates independently verifiable fence evidence. It
contains no cloud/BMC credentials and does not trigger VM restore or failover.
"""
from __future__ import annotations
import json
import re
import sqlite3
import time
from pathlib import Path
from typing import Protocol, Any

RECEIPT_VERSION = 1
AUTHORITY_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:/-]{0,127}$")
IDENTITY_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:/-]{0,255}$")
PROOF_FIELDS = {"key_id", "signature"}
RECEIPT_FIELDS = {
    "version", "authority_id", "adapter_id", "source_worker_id",
    "infrastructure_instance_id", "instance_generation",
    "source_execution_epoch", "operation_id", "status", "observed_at",
    "evidence_ref", "restart_blocked", "proof",
}


class FenceError(RuntimeError):
    pass


class InfrastructureFenceAdapter(Protocol):
    """An adapter talks to a provider/BMC control plane, never to the worker."""

    def request_fence(self, *, instance_id: str, instance_generation: str,
                      operation_id: str) -> dict[str, Any]: ...

    def query_fence(self, *, operation_id: str) -> dict[str, Any] | None: ...


class FenceReceiptValidator:
    def __init__(self, trusted_authorities, verify_proof, *,
                 max_age_seconds=300, max_future_skew_seconds=30):
        self.trusted_authorities = frozenset(trusted_authorities)
        if not self.trusted_authorities:
            raise ValueError("at least one explicitly trusted fencing authority is required")
        if not callable(verify_proof):
            raise ValueError("a proof verifier callback is required")
        if type(max_age_seconds) is not int or not 1 <= max_age_seconds <= 86400:
            raise ValueError("invalid receipt maximum age")
        if type(max_future_skew_seconds) is not int or not 0 <= max_future_skew_seconds <= 300:
            raise ValueError("invalid receipt clock-skew policy")
        self.verify_proof = verify_proof
        self.max_age_seconds = max_age_seconds
        self.max_future_skew_seconds = max_future_skew_seconds

    @staticmethod
    def _identity(value, field):
        if not isinstance(value, str) or not IDENTITY_RE.fullmatch(value):
            raise FenceError(f"invalid {field}")
        return value

    def validate(self, receipt, expected, *, now=None):
        if not isinstance(receipt, dict) or set(receipt) != RECEIPT_FIELDS:
            raise FenceError("fence receipt schema mismatch")
        if type(receipt["version"]) is not int or receipt["version"] != RECEIPT_VERSION:
            raise FenceError("unsupported fence receipt version")
        authority = receipt["authority_id"]
        if not isinstance(authority, str) or not AUTHORITY_ID_RE.fullmatch(authority):
            raise FenceError("invalid fencing authority identity")
        if authority not in self.trusted_authorities:
            raise FenceError("fencing authority is not trusted")
        self._identity(receipt["adapter_id"], "adapter_id")
        for field in ("source_worker_id", "infrastructure_instance_id",
                      "instance_generation", "operation_id"):
            self._identity(receipt[field], field)
        if type(receipt["source_execution_epoch"]) is not int or receipt["source_execution_epoch"] < 1:
            raise FenceError("invalid source execution epoch")
        for field in ("source_worker_id", "infrastructure_instance_id",
                      "instance_generation", "source_execution_epoch", "operation_id"):
            if receipt[field] != expected.get(field):
                raise FenceError(f"fence receipt {field} does not match requested source")
        if receipt["status"] != "fenced" or receipt["restart_blocked"] is not True:
            raise FenceError("authority has not proven a terminal non-restartable fence")
        observed = receipt["observed_at"]
        if type(observed) not in (int, float) or observed <= 0:
            raise FenceError("invalid provider observation timestamp")
        now = time.time() if now is None else now
        if observed > now + self.max_future_skew_seconds:
            raise FenceError("fence receipt observation is in the future")
        if now - observed > self.max_age_seconds:
            raise FenceError("fence receipt is too old")
        evidence = receipt["evidence_ref"]
        if not isinstance(evidence, str) or not evidence.strip() or len(evidence) > 512:
            raise FenceError("invalid provider evidence reference")
        proof = receipt["proof"]
        if not isinstance(proof, dict) or set(proof) != PROOF_FIELDS:
            raise FenceError("fence receipt proof schema mismatch")
        if not isinstance(proof["key_id"], str) or not proof["key_id"] or len(proof["key_id"]) > 128:
            raise FenceError("invalid proof key identity")
        if not isinstance(proof["signature"], str) or not proof["signature"] or len(proof["signature"]) > 4096:
            raise FenceError("invalid proof signature")
        try:
            verified = self.verify_proof(authority, receipt)
        except Exception as exc:
            raise FenceError("fence receipt proof verification failed") from exc
        if verified is not True:
            raise FenceError("fence receipt signature/provider proof is not valid")
        return json.loads(json.dumps(receipt, sort_keys=True))


class FenceCoordinator:
    """Durable fence-operation journal; never launches a restore."""

    def __init__(self, database, validator: FenceReceiptValidator):
        self.database = str(database)
        self.validator = validator
        Path(self.database).parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS vm_fence_operations(
                operation_id TEXT PRIMARY KEY, vm_id TEXT NOT NULL,
                source_worker_id TEXT NOT NULL, infrastructure_instance_id TEXT NOT NULL,
                instance_generation TEXT NOT NULL, source_execution_epoch INTEGER NOT NULL,
                state TEXT NOT NULL, request_json TEXT NOT NULL, receipt_json TEXT,
                error TEXT, created_at REAL NOT NULL, updated_at REAL NOT NULL
            )""")

    def _connect(self):
        db = sqlite3.connect(self.database, timeout=15, isolation_level=None)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA busy_timeout=15000")
        return db

    @staticmethod
    def _json(value):
        return json.dumps(value, sort_keys=True, separators=(",", ":"))

    def begin(self, *, operation_id, vm_id, source_worker_id,
              infrastructure_instance_id, instance_generation, source_execution_epoch):
        values = (operation_id, vm_id, source_worker_id, infrastructure_instance_id, instance_generation)
        if any(not isinstance(value, str) or not IDENTITY_RE.fullmatch(value) for value in values):
            raise FenceError("invalid fence operation identity")
        if type(source_execution_epoch) is not int or source_execution_epoch < 1:
            raise FenceError("invalid source execution epoch")
        request = {"vm_id": vm_id, "source_worker_id": source_worker_id,
                   "infrastructure_instance_id": infrastructure_instance_id,
                   "instance_generation": instance_generation,
                   "source_execution_epoch": source_execution_epoch}
        now = time.time()
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT * FROM vm_fence_operations WHERE operation_id=?",
                             (operation_id,)).fetchone()
            if row:
                if self._json(json.loads(row["request_json"])) != self._json(request):
                    db.rollback()
                    raise FenceError("operation ID was reused for a different source identity")
                db.commit()
                return self.get(operation_id)
            db.execute("""INSERT INTO vm_fence_operations(
                operation_id,vm_id,source_worker_id,infrastructure_instance_id,
                instance_generation,source_execution_epoch,state,request_json,created_at,updated_at)
                VALUES(?,?,?,?,?,?,'fencing_requested',?,?,?)""",
                (operation_id, vm_id, source_worker_id, infrastructure_instance_id,
                 instance_generation, source_execution_epoch, self._json(request), now, now))
            db.commit()
        return self.get(operation_id)

    def mark_uncertain(self, operation_id, reason):
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT state FROM vm_fence_operations WHERE operation_id=?",
                             (operation_id,)).fetchone()
            if not row or row["state"] not in {"fencing_requested", "fencing_uncertain"}:
                db.rollback()
                raise FenceError("fence operation cannot enter uncertain state")
            db.execute("UPDATE vm_fence_operations SET state='fencing_uncertain',error=?,updated_at=? WHERE operation_id=?",
                       (str(reason)[:512], time.time(), operation_id))
            db.commit()
        return self.get(operation_id)

    def accept_receipt(self, operation_id, receipt, *, now=None):
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT * FROM vm_fence_operations WHERE operation_id=?",
                             (operation_id,)).fetchone()
            if not row:
                db.rollback()
                raise FenceError("unknown fence operation")
            expected = {"source_worker_id": row["source_worker_id"],
                        "infrastructure_instance_id": row["infrastructure_instance_id"],
                        "instance_generation": row["instance_generation"],
                        "source_execution_epoch": row["source_execution_epoch"],
                        "operation_id": operation_id}
            validated = self.validator.validate(receipt, expected, now=now)
            encoded = self._json(validated)
            if row["state"] == "fenced":
                if row["receipt_json"] != encoded:
                    db.rollback()
                    raise FenceError("fenced operation cannot be replaced by different evidence")
                db.commit()
                return self.get(operation_id)
            if row["state"] not in {"fencing_requested", "fencing_uncertain"}:
                db.rollback()
                raise FenceError("fence operation is not awaiting evidence")
            db.execute("""UPDATE vm_fence_operations SET state='fenced',receipt_json=?,
                error=NULL,updated_at=? WHERE operation_id=?""",
                (encoded, time.time(), operation_id))
            db.commit()
        return self.get(operation_id)

    def get(self, operation_id):
        with self._connect() as db:
            row = db.execute("SELECT * FROM vm_fence_operations WHERE operation_id=?",
                             (operation_id,)).fetchone()
        if not row:
            raise KeyError(operation_id)
        result = dict(row)
        result["request"] = json.loads(result.pop("request_json"))
        result["receipt"] = json.loads(result.pop("receipt_json")) if result.get("receipt_json") else None
        return result

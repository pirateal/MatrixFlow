#!/usr/bin/env python3
"""Durable, versioned HyperCloud worker execution leases.

This is cooperative worker-side authorization and a watchdog primitive. It is
not infrastructure fencing and must not authorize lost-worker failover.
"""
from __future__ import annotations
import secrets
import sqlite3
import threading
import time
from pathlib import Path

LEASE_VERSION = 1
MIN_TTL_SECONDS = 3
MAX_TTL_SECONDS = 90


class ExecutionLeaseError(RuntimeError):
    pass


class ExecutionLeaseGuard:
    """Persist anti-replay state and enforce a local monotonic lease deadline.

    The caller must invoke accept() only after the containing Mux RPC has
    authenticated the worker/controller session. The watchdog callback should
    stop/isolate all guests owned by this worker. No lease survives process
    restart: a fresh controller renewal with a higher sequence is required.
    """

    def __init__(self, database, worker_id, on_expire, *, clock=None):
        if not isinstance(worker_id, str) or not worker_id or len(worker_id) > 128:
            raise ValueError("invalid worker_id")
        if not callable(on_expire):
            raise ValueError("on_expire callback is required")
        self.database = str(database)
        Path(self.database).parent.mkdir(parents=True, exist_ok=True)
        self.worker_id = worker_id
        self.on_expire = on_expire
        self._clock = clock or (lambda: time.clock_gettime(time.CLOCK_BOOTTIME)
                               if hasattr(time, "CLOCK_BOOTTIME") else time.monotonic())
        try:
            self.boot_id = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        except OSError:
            self.boot_id = "unknown"
        self._lock = threading.RLock()
        self._deadline = None
        self._epoch = 0
        self._lease_id = None
        self._sequence = 0
        self._expired_notified = False
        self._watchdog_thread = None
        self._watchdog_stop = threading.Event()
        with self._connect() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS worker_execution_lease (
                worker_id TEXT PRIMARY KEY, epoch INTEGER NOT NULL,
                lease_id TEXT NOT NULL, sequence INTEGER NOT NULL,
                revoked INTEGER NOT NULL DEFAULT 0, updated_at REAL NOT NULL,
                expires_at_boot REAL, boot_id TEXT
            )""")
            columns = {row[1] for row in db.execute("PRAGMA table_info(worker_execution_lease)")}
            if "expires_at_boot" not in columns:
                db.execute("ALTER TABLE worker_execution_lease ADD COLUMN expires_at_boot REAL")
            if "boot_id" not in columns:
                db.execute("ALTER TABLE worker_execution_lease ADD COLUMN boot_id TEXT")

    def _connect(self):
        db = sqlite3.connect(self.database, timeout=15, isolation_level=None)
        db.execute("PRAGMA busy_timeout=15000")
        return db

    def accept(self, grant, *, authenticated_worker_id):
        if authenticated_worker_id != self.worker_id:
            raise ExecutionLeaseError("authenticated worker identity mismatch")
        required = {"version", "worker_id", "epoch", "lease_id", "sequence", "ttl_seconds"}
        if not isinstance(grant, dict) or set(grant) != required:
            raise ExecutionLeaseError("execution lease schema mismatch")
        if grant["version"] != LEASE_VERSION or grant["worker_id"] != self.worker_id:
            raise ExecutionLeaseError("execution lease version or worker mismatch")
        epoch, sequence, ttl = grant["epoch"], grant["sequence"], grant["ttl_seconds"]
        lease_id = grant["lease_id"]
        if type(epoch) is not int or epoch < 1 or type(sequence) is not int or sequence < 1:
            raise ExecutionLeaseError("invalid execution epoch or sequence")
        if not isinstance(lease_id, str) or len(lease_id) < 16 or len(lease_id) > 128:
            raise ExecutionLeaseError("invalid lease identity")
        if type(ttl) not in (int, float) or not MIN_TTL_SECONDS <= ttl <= MAX_TTL_SECONDS:
            raise ExecutionLeaseError("execution lease TTL outside policy")
        now = time.time()
        with self._lock, self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT epoch,lease_id,sequence,revoked FROM worker_execution_lease WHERE worker_id=?",
                             (self.worker_id,)).fetchone()
            if row:
                old_epoch, old_id, old_seq, old_revoked = row
                if epoch < old_epoch:
                    db.rollback()
                    raise ExecutionLeaseError("stale execution epoch")
                if epoch == old_epoch:
                    if lease_id != old_id or sequence <= old_seq or old_revoked:
                        db.rollback()
                        raise ExecutionLeaseError("replayed, reordered, or revoked execution lease")
                elif epoch <= old_epoch:
                    db.rollback()
                    raise ExecutionLeaseError("execution epoch did not advance")
            deadline = self._clock() + float(ttl)
            db.execute("""INSERT INTO worker_execution_lease
                (worker_id,epoch,lease_id,sequence,revoked,updated_at,expires_at_boot,boot_id)
                VALUES(?,?,?,?,0,?,?,?) ON CONFLICT(worker_id) DO UPDATE SET
                epoch=excluded.epoch,lease_id=excluded.lease_id,sequence=excluded.sequence,
                revoked=0,updated_at=excluded.updated_at,
                expires_at_boot=excluded.expires_at_boot,boot_id=excluded.boot_id""",
                (self.worker_id, epoch, lease_id, sequence, now, deadline, self.boot_id))
            db.commit()
            self._epoch = epoch
            self._lease_id = lease_id
            self._sequence = sequence
            self._deadline = deadline
            self._expired_notified = False
        return {"accepted": True, "worker_id": self.worker_id, "epoch": epoch, "sequence": sequence}

    def revoke(self, *, epoch, lease_id, authenticated_worker_id):
        if authenticated_worker_id != self.worker_id:
            raise ExecutionLeaseError("authenticated worker identity mismatch")
        with self._lock, self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT epoch,lease_id FROM worker_execution_lease WHERE worker_id=?",
                             (self.worker_id,)).fetchone()
            if not row or row != (epoch, lease_id):
                db.rollback()
                raise ExecutionLeaseError("revoke does not match current execution lease")
            db.execute("UPDATE worker_execution_lease SET revoked=1,expires_at_boot=0,updated_at=? WHERE worker_id=?",
                       (time.time(), self.worker_id))
            db.commit()
            self._deadline = None
        self._expire_once("controller revoked execution lease")
        return {"revoked": True, "epoch": epoch}

    def start_watchdog(self, interval_seconds=0.25):
        """Start a daemon watchdog; it remains active while the worker process lives."""
        if type(interval_seconds) not in (int, float) or not 0.05 <= interval_seconds <= 2:
            raise ValueError("watchdog interval must be 0.05..2 seconds")
        with self._lock:
            if self._watchdog_thread and self._watchdog_thread.is_alive():
                return False
            self._watchdog_stop.clear()
            def run():
                while not self._watchdog_stop.wait(interval_seconds):
                    try:
                        self.tick()
                    except Exception as exc:
                        with self._lock:
                            self._deadline = None
                        try:
                            self._expire_once("lease watchdog state check failed: " + type(exc).__name__)
                        except Exception:
                            pass
            self._watchdog_thread = threading.Thread(target=run, name="hypercloud-lease-watchdog", daemon=True)
            self._watchdog_thread.start()
            return True

    def stop_watchdog(self):
        self._watchdog_stop.set()
        thread = self._watchdog_thread
        if thread and thread is not threading.current_thread():
            thread.join(timeout=2)

    def tick(self):
        """Check lease identity, anti-replay sequence and expiry atomically.

        Expiry is persisted as revocation for this epoch/lease. A delayed
        renewal from the same epoch cannot resurrect an expired authorization;
        reconnect must obtain a strictly newer controller epoch.
        """
        reason = None
        with self._lock:
            deadline = self._deadline
            epoch, lease_id, sequence = self._epoch, self._lease_id, self._sequence
            if deadline is None:
                return False
            with self._connect() as db:
                db.execute("BEGIN IMMEDIATE")
                row = db.execute(
                    "SELECT epoch,lease_id,sequence,revoked FROM worker_execution_lease WHERE worker_id=?",
                    (self.worker_id,)).fetchone()
                if not row:
                    db.commit()
                    self._deadline = None
                    reason = "execution lease record disappeared"
                elif row[0] != epoch or row[1] != lease_id or row[2] != sequence:
                    # A newer accepted session/renewal supersedes this guard.
                    db.commit()
                    self._deadline = None
                    return True
                elif row[3]:
                    db.commit()
                    self._deadline = None
                    reason = "execution lease revoked"
                elif self._clock() < deadline:
                    db.commit()
                    return False
                else:
                    db.execute(
                        """UPDATE worker_execution_lease
                           SET revoked=1,expires_at_boot=0,updated_at=?
                           WHERE worker_id=? AND epoch=? AND lease_id=? AND sequence=? AND revoked=0""",
                        (time.time(), self.worker_id, epoch, lease_id, sequence))
                    db.commit()
                    self._deadline = None
                    reason = "execution lease expired"
        if reason:
            self._expire_once(reason)
            return True
        return False

    def _expire_once(self, reason):
        with self._lock:
            if self._expired_notified:
                return
            self._expired_notified = True
        self.on_expire(reason)

    def status(self):
        with self._lock, self._connect() as db:
            row = db.execute("SELECT epoch,sequence,revoked FROM worker_execution_lease WHERE worker_id=?",
                             (self.worker_id,)).fetchone()
            active = (self._deadline is not None and self._clock() < self._deadline
                      and row is not None and row[0] == self._epoch
                      and not bool(row[2]))
            return {"worker_id": self.worker_id, "authorized": active,
                    "epoch": row[0] if row else 0,
                    "sequence": row[1] if row else 0,
                    "revoked": bool(row[2]) if row else False,
                    "deadline_remaining": max(0.0, self._deadline - self._clock()) if active else 0.0}

#!/usr/bin/env python3
"""Deterministic lease/control-plane fault injection; no real provider required."""
import sqlite3
import tempfile
import unittest
from pathlib import Path

from execution_lease import ExecutionLeaseError, ExecutionLeaseGuard
from lease_supervisor import HostLeaseSupervisor


class FakeClock:
    def __init__(self, value=50.0):
        self.value = value
    def __call__(self):
        return self.value
    def advance(self, seconds):
        self.value += seconds


class FakeManager:
    def __init__(self):
        self.running = ["vm-a"]
        self.stopped = []
    def list(self):
        return [{"vm_id": vm, "running": True} for vm in self.running]
    def stop(self, vm_id):
        self.stopped.append(vm_id)
        self.running.remove(vm_id)
        return {"vm_id": vm_id, "state": "stopped", "running": False}


class LeaseFaultInjectionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = Path(self.tmp.name) / "lease.sqlite3"
        self.clock = FakeClock()
        self.expired = []
        self.guard = ExecutionLeaseGuard(self.db, "worker-a", self.expired.append,
                                         clock=self.clock)

    def tearDown(self):
        self.tmp.cleanup()

    def grant(self, epoch=1, sequence=1, ttl=5, lease_id="lease-fault-0000001"):
        return {"version": 1, "worker_id": "worker-a", "epoch": epoch,
                "lease_id": lease_id, "sequence": sequence, "ttl_seconds": ttl}

    def test_delayed_renewal_after_deadline_is_rejected_and_revoked(self):
        self.guard.accept(self.grant(), authenticated_worker_id="worker-a")
        self.clock.advance(6)
        self.assertTrue(self.guard.tick())
        with sqlite3.connect(self.db) as db:
            revoked = db.execute("SELECT revoked FROM worker_execution_lease WHERE worker_id=?",
                                 ("worker-a",)).fetchone()[0]
        self.assertEqual(revoked, 1)
        with self.assertRaises(ExecutionLeaseError):
            self.guard.accept(self.grant(sequence=2), authenticated_worker_id="worker-a")

    def test_replayed_and_out_of_order_renewals_are_rejected(self):
        self.guard.accept(self.grant(), authenticated_worker_id="worker-a")
        for sequence in (1, 0):
            with self.assertRaises(ExecutionLeaseError):
                self.guard.accept(self.grant(sequence=sequence), authenticated_worker_id="worker-a")

    def test_controller_reconnect_with_new_epoch_restores_authorization(self):
        self.guard.accept(self.grant(), authenticated_worker_id="worker-a")
        self.clock.advance(6)
        self.guard.tick()
        self.guard.accept(self.grant(epoch=2, sequence=1, lease_id="lease-fault-0000002"),
                          authenticated_worker_id="worker-a")
        self.assertTrue(self.guard.status()["authorized"])

    def test_supervisor_fails_closed_when_lease_database_is_unavailable(self):
        manager = FakeManager()
        supervisor = HostLeaseSupervisor(self.db, Path(self.tmp.name) / "vm.sqlite3",
            Path(self.tmp.name) / "logs", "worker-a", manager=manager,
            clock=self.clock, boot_id="boot-a")
        Path(self.db).unlink()
        result = supervisor.tick()
        self.assertFalse(result["authorized"])
        self.assertEqual(manager.stopped, ["vm-a"])
        self.assertTrue(result["complete"])

    def test_supervisor_fails_closed_on_malformed_lease_row(self):
        manager = FakeManager()
        with sqlite3.connect(self.db) as db:
            db.execute("""CREATE TABLE worker_execution_lease(
                worker_id TEXT PRIMARY KEY, epoch INTEGER, lease_id TEXT, sequence INTEGER,
                revoked INTEGER, updated_at REAL, expires_at_boot REAL, boot_id TEXT)""")
            db.execute("INSERT INTO worker_execution_lease VALUES(?,?,?,?,?,?,?,?)",
                       ("worker-a", 0, "", 0, 0, 1.0, 999.0, "boot-a"))
        supervisor = HostLeaseSupervisor(self.db, Path(self.tmp.name) / "vm.sqlite3",
            Path(self.tmp.name) / "logs", "worker-a", manager=manager,
            clock=self.clock, boot_id="boot-a")
        result = supervisor.tick()
        self.assertFalse(result["authorized"])
        self.assertEqual(manager.stopped, ["vm-a"])


if __name__ == "__main__":
    unittest.main(verbosity=2)

#!/usr/bin/env python3
import tempfile
import sqlite3
import unittest
import threading
from pathlib import Path

from execution_lease import ExecutionLeaseError, ExecutionLeaseGuard


class FakeClock:
    def __init__(self):
        self.value = 100.0
    def __call__(self):
        return self.value
    def advance(self, seconds):
        self.value += seconds


class ExecutionLeaseGuardTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.clock = FakeClock()
        self.expired = []
        self.db = Path(self.temp.name) / "worker-lease.sqlite3"
        self.guard = ExecutionLeaseGuard(self.db, "worker-a", self.expired.append,
                                         clock=self.clock)

    def tearDown(self):
        self.temp.cleanup()

    def grant(self, epoch=1, sequence=1, lease_id="lease-identity-0001", ttl=10):
        return {"version": 1, "worker_id": "worker-a", "epoch": epoch,
                "lease_id": lease_id, "sequence": sequence, "ttl_seconds": ttl}

    def test_existing_worker_lease_database_is_migrated_for_host_supervisor(self):
        legacy=Path(self.temp.name)/"legacy-lease.sqlite3"
        with sqlite3.connect(legacy) as db:
            db.execute("""CREATE TABLE worker_execution_lease(
                worker_id TEXT PRIMARY KEY,epoch INTEGER NOT NULL,lease_id TEXT NOT NULL,
                sequence INTEGER NOT NULL,revoked INTEGER NOT NULL DEFAULT 0,updated_at REAL NOT NULL)""")
        migrated=ExecutionLeaseGuard(legacy,"worker-a",self.expired.append,clock=self.clock)
        with sqlite3.connect(legacy) as db:
            columns={row[1] for row in db.execute("PRAGMA table_info(worker_execution_lease)")}
        self.assertIn("expires_at_boot",columns)
        self.assertIn("boot_id",columns)
        self.assertFalse(migrated.status()["authorized"])

    def test_accepts_grant_and_strictly_increasing_renewal(self):
        self.guard.accept(self.grant(), authenticated_worker_id="worker-a")
        self.assertTrue(self.guard.status()["authorized"])
        self.guard.accept(self.grant(sequence=2), authenticated_worker_id="worker-a")
        self.assertEqual(self.guard.status()["epoch"], 1)
        self.assertEqual(self.guard.status()["sequence"], 2)

    def test_rejects_stale_epoch_replay_and_out_of_order_sequence(self):
        self.guard.accept(self.grant(epoch=3, sequence=2), authenticated_worker_id="worker-a")
        for grant in (self.grant(epoch=2, sequence=99),
                      self.grant(epoch=3, sequence=2),
                      self.grant(epoch=3, sequence=1),
                      self.grant(epoch=3, sequence=3, lease_id="different-lease-0001")):
            with self.assertRaises(ExecutionLeaseError):
                self.guard.accept(grant, authenticated_worker_id="worker-a")

    def test_rejects_wrong_authenticated_worker_and_invalid_ttl(self):
        with self.assertRaises(ExecutionLeaseError):
            self.guard.accept(self.grant(), authenticated_worker_id="worker-b")
        with self.assertRaises(ExecutionLeaseError):
            self.guard.accept(self.grant(ttl=120), authenticated_worker_id="worker-a")

    def test_expiry_invokes_watchdog_once(self):
        self.guard.accept(self.grant(ttl=5), authenticated_worker_id="worker-a")
        self.clock.advance(6)
        self.assertTrue(self.guard.tick())
        self.assertFalse(self.guard.tick())
        self.assertEqual(self.expired, ["execution lease expired"])
        self.assertFalse(self.guard.status()["authorized"])

    def test_restart_does_not_restore_old_live_deadline_or_accept_replay(self):
        self.guard.accept(self.grant(), authenticated_worker_id="worker-a")
        restarted = ExecutionLeaseGuard(self.db, "worker-a", self.expired.append,
                                        clock=self.clock)
        self.assertFalse(restarted.status()["authorized"])
        with self.assertRaises(ExecutionLeaseError):
            restarted.accept(self.grant(), authenticated_worker_id="worker-a")
        restarted.accept(self.grant(sequence=2), authenticated_worker_id="worker-a")
        self.assertTrue(restarted.status()["authorized"])

    def test_watchdog_thread_runs_expiry_callback(self):
        fired = threading.Event()
        guard = ExecutionLeaseGuard(self.db, "worker-a", lambda reason: (self.expired.append(reason), fired.set()),
                                    clock=self.clock)
        guard.accept(self.grant(ttl=5), authenticated_worker_id="worker-a")
        guard.start_watchdog(interval_seconds=0.05)
        self.clock.advance(6)
        self.assertTrue(fired.wait(1))
        self.assertEqual(self.expired, ["execution lease expired"])
        guard.stop_watchdog()

    def test_external_controller_revoke_triggers_watchdog_stop(self):
        self.guard.accept(self.grant(), authenticated_worker_id="worker-a")
        with self.guard._connect() as db:
            db.execute("UPDATE worker_execution_lease SET revoked=1 WHERE worker_id='worker-a'")
        self.assertFalse(self.guard.status()["authorized"])
        self.assertTrue(self.guard.tick())
        self.assertEqual(self.expired, ["execution lease revoked"])

    def test_superseded_guard_cannot_stop_guests_for_newer_epoch(self):
        old = self.guard
        old.accept(self.grant(epoch=1), authenticated_worker_id="worker-a")
        newer = ExecutionLeaseGuard(self.db, "worker-a", self.expired.append, clock=self.clock)
        newer.accept(self.grant(epoch=2, lease_id="lease-identity-0002", ttl=30), authenticated_worker_id="worker-a")
        self.clock.advance(11)
        self.assertTrue(old.tick())
        self.assertEqual(self.expired, [])
        self.assertTrue(newer.status()["authorized"])

    def test_revoke_is_bound_to_current_lease(self):
        self.guard.accept(self.grant(), authenticated_worker_id="worker-a")
        with self.assertRaises(ExecutionLeaseError):
            self.guard.revoke(epoch=1, lease_id="wrong-lease-000000", authenticated_worker_id="worker-a")
        self.guard.revoke(epoch=1, lease_id="lease-identity-0001", authenticated_worker_id="worker-a")
        self.assertFalse(self.guard.status()["authorized"])
        self.assertEqual(self.expired, ["controller revoked execution lease"])
        with self.assertRaises(ExecutionLeaseError):
            self.guard.accept(self.grant(sequence=2), authenticated_worker_id="worker-a")

    def test_expired_lease_cannot_be_revived_by_delayed_same_epoch_renewal(self):
        self.guard.accept(self.grant(ttl=5), authenticated_worker_id="worker-a")
        self.clock.advance(6)
        self.assertTrue(self.guard.tick())
        self.assertFalse(self.guard.status()["authorized"])
        with self.assertRaises(ExecutionLeaseError):
            self.guard.accept(self.grant(sequence=2), authenticated_worker_id="worker-a")
        self.assertEqual(self.expired, ["execution lease expired"])

    def test_reconnect_requires_new_epoch_after_local_expiry(self):
        self.guard.accept(self.grant(ttl=5), authenticated_worker_id="worker-a")
        self.clock.advance(6)
        self.guard.tick()
        self.guard.accept(self.grant(epoch=2, sequence=1, lease_id="lease-identity-0002"),
                          authenticated_worker_id="worker-a")
        self.assertTrue(self.guard.status()["authorized"])
        self.assertEqual(self.guard.status()["epoch"], 2)

    def test_old_guard_does_not_expire_newer_sequence_accepted_by_reconnected_guard(self):
        old = self.guard
        old.accept(self.grant(ttl=5), authenticated_worker_id="worker-a")
        newer = ExecutionLeaseGuard(self.db, "worker-a", self.expired.append, clock=self.clock)
        newer.accept(self.grant(sequence=2, ttl=30), authenticated_worker_id="worker-a")
        self.clock.advance(6)
        self.assertTrue(old.tick())
        self.assertEqual(self.expired, [])
        self.assertTrue(newer.status()["authorized"])


if __name__ == "__main__":
    unittest.main()

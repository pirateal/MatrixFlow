#!/usr/bin/env python3
"""Host-level HyperCloud lease watchdog, intended to run under systemd."""
from __future__ import annotations
import argparse
import json
import sqlite3
import time
from pathlib import Path

from microvm_manager import MicroVmManager


def host_boot_id():
    try:
        value = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    except OSError as exc:
        raise RuntimeError("Linux boot ID is unavailable; refusing supervisor startup") from exc
    if not value:
        raise RuntimeError("Linux boot ID is empty")
    return value


def boottime():
    clock_id = getattr(time, "CLOCK_BOOTTIME", None)
    if clock_id is None:
        raise RuntimeError("CLOCK_BOOTTIME is required for suspend-aware lease expiry")
    return time.clock_gettime(clock_id)


class HostLeaseSupervisor:
    """Independent process that stops managed guests without a live worker agent."""

    def __init__(self, lease_database, vm_database, log_root, worker_id, *,
                 manager=None, clock=None, boot_id=None):
        if not isinstance(worker_id, str) or not worker_id or len(worker_id) > 128:
            raise ValueError("invalid worker_id")
        self.lease_database = str(lease_database)
        self.worker_id = worker_id
        self.clock = clock or boottime
        self.boot_id = boot_id or host_boot_id()
        self.manager = manager or MicroVmManager(vm_database, log_root)

    def _lease_is_valid(self):
        try:
            db = sqlite3.connect(self.lease_database, timeout=5)
            try:
                row = db.execute("""SELECT epoch,lease_id,sequence,revoked,expires_at_boot,boot_id
                    FROM worker_execution_lease WHERE worker_id=?""", (self.worker_id,)).fetchone()
            finally:
                db.close()
        except sqlite3.Error:
            return False, "lease record unavailable"
        if not row:
            return False, "lease record absent"
        epoch, lease_id, sequence, revoked, expires_at, boot_id = row
        if type(epoch) is not int or epoch < 1 or not lease_id or type(sequence) is not int or sequence < 1:
            return False, "lease record malformed"
        if revoked:
            return False, "lease revoked"
        if boot_id != self.boot_id:
            return False, "host boot generation changed"
        if type(expires_at) not in (int, float) or expires_at <= self.clock():
            return False, "lease expired"
        return True, "lease valid"

    def tick(self):
        valid, reason = self._lease_is_valid()
        if valid:
            return {"authorized": True, "reason": reason, "stopped": [], "failures": []}
        stopped, failures = [], []
        try:
            records = self.manager.list()
        except Exception as exc:
            return {"authorized": False, "reason": reason, "stopped": [],
                    "failures": [{"vm_id": None, "error": type(exc).__name__}]}
        for vm in records:
            vm_id = vm.get("vm_id")
            if not isinstance(vm_id, str) or not vm_id:
                failures.append({"vm_id": None, "error": "invalid VM identity"})
                continue
            if not vm.get("running"):
                continue
            try:
                result = self.manager.stop(vm_id)
                if result.get("state") != "stopped" or result.get("running"):
                    raise RuntimeError("manager did not confirm stopped state")
                stopped.append(vm_id)
            except Exception as exc:
                failures.append({"vm_id": vm_id, "error": type(exc).__name__})
        return {"authorized": False, "reason": reason, "stopped": stopped,
                "failures": failures, "complete": not failures}

    def run(self, interval_seconds=0.5):
        if type(interval_seconds) not in (int, float) or not 0.1 <= interval_seconds <= 5:
            raise ValueError("supervisor interval must be 0.1..5 seconds")
        while True:
            result = self.tick()
            if not result["authorized"] and (result.get("stopped") or result.get("failures")):
                print("MATRIXFLOW_HOST_LEASE_SUPERVISOR", json.dumps({
                    "worker_id": self.worker_id, **result}, sort_keys=True), flush=True)
            time.sleep(interval_seconds)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker-id", required=True)
    parser.add_argument("--lease-database", required=True)
    parser.add_argument("--vm-database", required=True)
    parser.add_argument("--log-root", required=True)
    parser.add_argument("--interval", type=float, default=0.5)
    args = parser.parse_args()
    HostLeaseSupervisor(args.lease_database, args.vm_database, args.log_root,
                        args.worker_id).run(args.interval)


if __name__ == "__main__":
    main()

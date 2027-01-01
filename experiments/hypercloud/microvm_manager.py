#!/usr/bin/env python3
"""Worker-local QEMU microVM lifecycle manager.

The manager stores VM metadata in a SQLite database that can be the existing
HardwarePool database. It does not create a second worker registry and exposes
no network listener. A remote controller adapter must authenticate and
authorize requests before invoking this local API.
"""
from __future__ import annotations

import json
import os
import signal
import shutil
import sqlite3
import subprocess
import time
from pathlib import Path
from typing import Any

from qemu_microvm import VmSpecError, build_command, validate_spec


VM_SCHEMA = """
PRAGMA journal_mode=WAL;
CREATE TABLE IF NOT EXISTS virtual_machines (
    vm_id TEXT PRIMARY KEY,
    spec_json TEXT NOT NULL,
    state TEXT NOT NULL,
    pid INTEGER,
    log_path TEXT NOT NULL,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    last_exit_code INTEGER
);
CREATE INDEX IF NOT EXISTS virtual_machines_state ON virtual_machines(state);
"""


class MicroVmManagerError(RuntimeError):
    pass


class MicroVmManager:
    """Bounded local VM process lifecycle with durable metadata."""

    def __init__(
        self,
        database: str | Path,
        log_root: str | Path,
        *,
        max_total_vcpus: int = 4,
        max_total_memory_mb: int = 4096,
        max_total_disk_bytes: int = 8 * 1024 * 1024 * 1024,
        qemu_binary: str | None = None,
        host_architecture: str | None = None,
        kvm_device: Path = Path("/dev/kvm"),
        stop_grace_seconds: float = 5.0,
    ):
        if type(max_total_vcpus) is not int or max_total_vcpus < 1:
            raise ValueError("max_total_vcpus must be a positive integer")
        if type(max_total_memory_mb) is not int or max_total_memory_mb < 128:
            raise ValueError("max_total_memory_mb must be at least 128")
        if type(max_total_disk_bytes) is not int or max_total_disk_bytes < 1024 * 1024:
            raise ValueError("max_total_disk_bytes must be at least 1 MiB")
        if stop_grace_seconds <= 0:
            raise ValueError("stop_grace_seconds must be positive")

        self.database = str(database)
        self.log_root = Path(log_root).expanduser().resolve()
        self.log_root.mkdir(parents=True, exist_ok=True)
        Path(self.database).expanduser().resolve().parent.mkdir(parents=True, exist_ok=True)
        self.max_total_vcpus = max_total_vcpus
        self.max_total_memory_mb = max_total_memory_mb
        self.max_total_disk_bytes = max_total_disk_bytes
        self.qemu_binary = qemu_binary
        self.host_architecture = host_architecture
        self.kvm_device = kvm_device
        self.stop_grace_seconds = stop_grace_seconds
        self._children: dict[str, subprocess.Popen] = {}

        with self._connect() as db:
            db.executescript(VM_SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.database, timeout=15, isolation_level=None)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA busy_timeout=15000")
        return db

    @staticmethod
    def _pid_command(pid: int) -> list[str] | None:
        try:
            stat_text = Path(f"/proc/{pid}/stat").read_text()
            state = stat_text.rsplit(")", 1)[1].strip().split()[0]
            if state == "Z":
                return None
            raw = Path(f"/proc/{pid}/cmdline").read_bytes()
            return [part.decode(errors="replace") for part in raw.split(b"\0") if part]
        except (OSError, IndexError, ValueError):
            return None

    def _pid_matches(self, pid: int, vm_id: str) -> bool:
        argv = self._pid_command(pid)
        if not argv:
            return False
        return "-name" in argv and vm_id in argv and any("qemu-system-" in item for item in argv)

    def _row(self, vm_id: str):
        with self._connect() as db:
            return db.execute("SELECT * FROM virtual_machines WHERE vm_id=?", (vm_id,)).fetchone()

    def _reconcile_row(self, row: sqlite3.Row) -> dict[str, Any]:
        data = dict(row)
        pid = data["pid"]
        if data["state"] in {"starting", "running"}:
            running = bool(pid and self._pid_matches(int(pid), data["vm_id"]))
            new_state = "running" if running else "stopped"
            if new_state != data["state"]:
                with self._connect() as db:
                    db.execute(
                        "UPDATE virtual_machines SET state=?,updated_at=? WHERE vm_id=?",
                        (new_state, time.time(), data["vm_id"]),
                    )
                data["state"] = new_state
        data["spec"] = json.loads(data.pop("spec_json"))
        data["running"] = data["state"] == "running"
        return data

    def _active_reservations(self, db: sqlite3.Connection) -> tuple[int, int, int]:
        rows = db.execute(
            "SELECT spec_json FROM virtual_machines WHERE state IN ('starting','running')"
        ).fetchall()
        vcpus = memory = disk = 0
        for row in rows:
            spec = json.loads(row["spec_json"])
            vcpus += spec["vcpus"]
            memory += spec["memory_mb"]
            disk += Path(spec["disk_path"]).stat().st_size
        return vcpus, memory, disk

    def start(self, raw_spec: dict[str, Any]) -> dict[str, Any]:
        spec = validate_spec(raw_spec)
        vm_id = spec["vm_id"]
        # Reconcile all old reservations before enforcing host-wide limits.
        self.list()
        # Reconcile a previous row before deciding whether this VM already exists.
        previous = self._row(vm_id)
        if previous:
            current = self._reconcile_row(previous)
            if current["running"] or current["state"] == "starting":
                raise MicroVmManagerError(f"VM {vm_id} is already {current['state']}")

        log_path = self.log_root / f"{vm_id}.serial.log"
        now = time.time()
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            used_vcpus, used_memory, used_disk = self._active_reservations(db)
            disk_size = Path(spec["disk_path"]).stat().st_size
            if used_vcpus + spec["vcpus"] > self.max_total_vcpus:
                db.rollback()
                raise MicroVmManagerError("host vCPU reservation limit exceeded")
            if used_memory + spec["memory_mb"] > self.max_total_memory_mb:
                db.rollback()
                raise MicroVmManagerError("host memory reservation limit exceeded")
            if used_disk + disk_size > self.max_total_disk_bytes:
                db.rollback()
                raise MicroVmManagerError("host virtual-disk reservation limit exceeded")
            db.execute(
                """INSERT INTO virtual_machines
                   (vm_id,spec_json,state,pid,log_path,created_at,updated_at,last_exit_code)
                   VALUES(?,?,'starting',NULL,?,?,?,NULL)
                   ON CONFLICT(vm_id) DO UPDATE SET
                     spec_json=excluded.spec_json,state='starting',pid=NULL,
                     log_path=excluded.log_path,updated_at=excluded.updated_at,last_exit_code=NULL""",
                (vm_id, json.dumps(spec, sort_keys=True), str(log_path), now, now),
            )
            db.commit()

        try:
            argv = build_command(
                spec,
                qemu_binary=self.qemu_binary,
                host_architecture=self.host_architecture,
                kvm_device=self.kvm_device,
            )
            timeout_bin = shutil.which("timeout")
            if not timeout_bin:
                raise MicroVmManagerError("coreutils timeout is required to enforce VM lifetime")
            argv = [timeout_bin, "--signal=TERM", "--kill-after=5s",
                    str(spec["timeout_seconds"]), *argv]
            log_handle = log_path.open("ab", buffering=0)
            try:
                child = subprocess.Popen(
                    argv,
                    stdin=subprocess.DEVNULL,
                    stdout=log_handle,
                    stderr=subprocess.STDOUT,
                    close_fds=True,
                    start_new_session=True,
                )
            finally:
                log_handle.close()
        except Exception as exc:
            with self._connect() as db:
                db.execute(
                    "UPDATE virtual_machines SET state='failed',updated_at=? WHERE vm_id=?",
                    (time.time(), vm_id),
                )
            raise MicroVmManagerError(f"could not launch VM {vm_id}: {exc}") from exc

        # Wait for the executable to replace any shebang/interpreter shim so
        # the durable PID identity check observes the final QEMU argv.
        identity_deadline = time.monotonic() + 2.0
        while time.monotonic() < identity_deadline and not self._pid_matches(child.pid, vm_id):
            if child.poll() is not None:
                break
            time.sleep(0.02)
        if not self._pid_matches(child.pid, vm_id):
            try:
                os.killpg(child.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            child.wait(timeout=self.stop_grace_seconds)
            with self._connect() as db:
                db.execute(
                    "UPDATE virtual_machines SET state='failed',updated_at=?,last_exit_code=? WHERE vm_id=?",
                    (time.time(), child.returncode, vm_id),
                )
            raise MicroVmManagerError("QEMU process did not present the expected VM identity")

        self._children[vm_id] = child
        with self._connect() as db:
            db.execute(
                "UPDATE virtual_machines SET state='running',pid=?,updated_at=? WHERE vm_id=?",
                (child.pid, time.time(), vm_id),
            )
        return self.status(vm_id)

    def status(self, vm_id: str) -> dict[str, Any]:
        row = self._row(vm_id)
        if row is None:
            raise KeyError(vm_id)
        return self._reconcile_row(row)

    def list(self) -> list[dict[str, Any]]:
        with self._connect() as db:
            ids = [row["vm_id"] for row in db.execute(
                "SELECT vm_id FROM virtual_machines ORDER BY created_at,vm_id"
            )]
        return [self.status(vm_id) for vm_id in ids]

    def stop(self, vm_id: str) -> dict[str, Any]:
        current = self.status(vm_id)
        if not current["running"]:
            return current
        pid = int(current["pid"])
        if not self._pid_matches(pid, vm_id):
            raise MicroVmManagerError("refusing to signal a process that does not match the recorded QEMU VM")
        try:
            os.killpg(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass

        deadline = time.monotonic() + self.stop_grace_seconds
        while time.monotonic() < deadline and self._pid_matches(pid, vm_id):
            time.sleep(0.05)
        if self._pid_matches(pid, vm_id):
            os.killpg(pid, signal.SIGKILL)

        child = self._children.pop(vm_id, None)
        exit_code = child.wait(timeout=self.stop_grace_seconds) if child else None
        with self._connect() as db:
            db.execute(
                "UPDATE virtual_machines SET state='stopped',updated_at=?,last_exit_code=? WHERE vm_id=?",
                (time.time(), exit_code, vm_id),
            )
        return self.status(vm_id)


def main() -> int:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", required=True, help="Use the existing HardwarePool SQLite database")
    parser.add_argument("--log-root", required=True)
    sub = parser.add_subparsers(dest="action", required=True)
    status = sub.add_parser("list")
    start = sub.add_parser("start")
    start.add_argument("--spec", required=True)
    stop = sub.add_parser("stop")
    stop.add_argument("--vm-id", required=True)
    show = sub.add_parser("status")
    show.add_argument("--vm-id", required=True)
    args = parser.parse_args()
    manager = MicroVmManager(args.database, args.log_root)
    if args.action == "start":
        spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
        result = manager.start(spec)
    elif args.action == "stop":
        result = manager.stop(args.vm_id)
    elif args.action == "status":
        result = manager.status(args.vm_id)
    else:
        result = manager.list()
    print(json.dumps(result, indent=2, sort_keys=True, default=str), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

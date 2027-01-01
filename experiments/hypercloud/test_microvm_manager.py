#!/usr/bin/env python3
import json
import os
import tempfile
import time
import unittest
from pathlib import Path

from microvm_manager import MicroVmManager, MicroVmManagerError


class MicroVmManagerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.kernel = self.root / "kernel"
        self.initrd = self.root / "initrd"
        self.disk = self.root / "disk.raw"
        self.kernel.write_bytes(b"kernel")
        self.initrd.write_bytes(b"initrd")
        self.disk.write_bytes(b"x" * (1024 * 1024))
        self.fake_qemu = self.root / "qemu-system-x86_64"
        self.fake_qemu.write_text("#!/usr/bin/env python3\nimport time\ntime.sleep(60)\n", encoding="utf-8")
        self.fake_qemu.chmod(0o755)
        self.database = self.root / "pool.sqlite3"
        self.log_root = self.root / "logs"
        self.spec = {
            "vm_id": "manager-test-01",
            "architecture": "x86_64",
            "vcpus": 1,
            "memory_mb": 256,
            "kernel_path": str(self.kernel),
            "initramfs_path": str(self.initrd),
            "disk_path": str(self.disk),
            "acceleration": "tcg",
            "timeout_seconds": 90,
            "network": "none",
        }
        self.manager = MicroVmManager(
            self.database, self.log_root,
            max_total_vcpus=2, max_total_memory_mb=512,
            max_total_disk_bytes=4 * 1024 * 1024,
            qemu_binary=str(self.fake_qemu), host_architecture="x86_64",
            stop_grace_seconds=1,
        )

    def tearDown(self):
        for vm in self.manager.list():
            if vm["running"]:
                self.manager.stop(vm["vm_id"])
        self.temp.cleanup()

    def test_start_status_stop_lifecycle(self):
        started = self.manager.start(self.spec)
        self.assertEqual(started["state"], "running")
        self.assertTrue(started["pid"])
        self.assertTrue(Path(started["log_path"]).parent.exists())
        self.assertTrue(self.manager.status("manager-test-01")["running"])
        stopped = self.manager.stop("manager-test-01")
        self.assertEqual(stopped["state"], "stopped")
        self.assertFalse(stopped["running"])

    def test_database_survives_manager_recreation(self):
        started = self.manager.start(self.spec)
        restarted_manager = MicroVmManager(
            self.database, self.log_root, qemu_binary=str(self.fake_qemu),
            host_architecture="x86_64", stop_grace_seconds=1,
        )
        print("MICROVM_PID_DEBUG", started["pid"], restarted_manager._pid_command(int(started["pid"])))
        self.assertTrue(restarted_manager.status("manager-test-01")["running"])
        restarted_manager.stop("manager-test-01")

    def test_duplicate_running_vm_is_rejected(self):
        self.manager.start(self.spec)
        with self.assertRaises(MicroVmManagerError):
            self.manager.start(self.spec)

    def test_host_vcpu_reservation_is_enforced(self):
        self.manager.start(self.spec)
        second = {**self.spec, "vm_id": "manager-test-02", "vcpus": 2}
        with self.assertRaises(MicroVmManagerError):
            self.manager.start(second)

    def test_host_memory_reservation_is_enforced(self):
        self.manager.start(self.spec)
        second = {**self.spec, "vm_id": "manager-test-02", "memory_mb": 512}
        with self.assertRaises(MicroVmManagerError):
            self.manager.start(second)

    def test_unknown_vm_is_not_found(self):
        with self.assertRaises(KeyError):
            self.manager.status("missing-vm")


if __name__ == "__main__":
    unittest.main(verbosity=2)

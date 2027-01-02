#!/usr/bin/env python3
import tempfile
import unittest
from pathlib import Path

from qemu_microvm import VmSpecError, build_command, validate_spec


class QemuMicroVmTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.kernel = self.root / "kernel"
        self.initrd = self.root / "initrd"
        self.disk = self.root / "disk.raw"
        self.kernel.write_bytes(b"kernel")
        self.initrd.write_bytes(b"initrd")
        self.disk.write_bytes(b"x" * (1024 * 1024))
        self.spec = {
            "vm_id": "test-vm-01",
            "architecture": "x86_64",
            "vcpus": 1,
            "memory_mb": 256,
            "kernel_path": str(self.kernel),
            "initramfs_path": str(self.initrd),
            "disk_path": str(self.disk),
            "acceleration": "tcg",
            "timeout_seconds": 60,
            "network": "none",
        }

    def tearDown(self):
        self.temp.cleanup()

    def test_valid_spec_normalizes_paths_and_architecture(self):
        vm = validate_spec({**self.spec, "architecture": "amd64"})
        self.assertEqual(vm["architecture"], "x86_64")
        self.assertEqual(vm["network"], "none")

    def test_command_is_argv_and_contains_no_network(self):
        argv = build_command(self.spec, qemu_binary="/usr/bin/qemu-system-x86_64", host_architecture="x86_64")
        self.assertEqual(argv[0], "/usr/bin/qemu-system-x86_64")
        self.assertIn("q35,accel=tcg", argv)
        self.assertIn("virtio-blk-pci,drive=vdisk", argv)
        self.assertNotIn("-netdev", argv)
        self.assertNotIn("-nic", argv)

    def test_arm_command_uses_arm_machine_and_device(self):
        vm = {**self.spec, "architecture": "aarch64"}
        argv = build_command(vm, qemu_binary="/usr/bin/qemu-system-aarch64", host_architecture="aarch64")
        self.assertIn("virt,accel=tcg", argv)
        self.assertIn("virtio-blk-device,drive=vdisk", argv)

    def test_rejects_arbitrary_qemu_arguments(self):
        with self.assertRaises(VmSpecError):
            validate_spec({**self.spec, "qemu_args": ["-netdev", "user"]})

    def test_rejects_malformed_acceleration_type(self):
        with self.assertRaises(VmSpecError):
            validate_spec({**self.spec, "acceleration": ["tcg", "kvm"]})

    def test_rejects_unsafe_network_enablement(self):
        with self.assertRaises(VmSpecError):
            validate_spec({**self.spec, "network": "user"})
        with self.assertRaises(VmSpecError):
            validate_spec({**self.spec, "network": {
                "mode": "user",
                "services": [{"name": "echo", "guest_port": 19391, "host_port": 29191}],
                "bind": "0.0.0.0",
            }})

    def test_loopback_guest_service_network_is_typed_and_bounded(self):
        profile = {"mode": "user", "services": [
            {"name": "echo", "guest_port": 19391, "host_port": 29191}
        ]}
        vm = validate_spec({**self.spec, "network": profile})
        self.assertEqual(vm["network"]["mode"], "user")
        argv = build_command({**self.spec, "network": profile},
                             qemu_binary="/usr/bin/qemu-system-x86_64",
                             host_architecture="x86_64")
        self.assertIn("user,id=net0,restrict=on,hostfwd=tcp:127.0.0.1:29191-:19391", argv)
        self.assertIn("virtio-net-pci,netdev=net0", argv)

    def test_rejects_resource_oversubscription(self):
        with self.assertRaises(VmSpecError):
            validate_spec({**self.spec, "memory_mb": 8192})
        with self.assertRaises(VmSpecError):
            validate_spec({**self.spec, "vcpus": 16})

    def test_rejects_cross_architecture_execution(self):
        with self.assertRaises(VmSpecError):
            build_command(self.spec, qemu_binary="/usr/bin/qemu-system-x86_64", host_architecture="aarch64")

    def test_kvm_fails_closed_without_accessible_device(self):
        vm = {**self.spec, "acceleration": "kvm"}
        with self.assertRaises(VmSpecError):
            build_command(vm, qemu_binary="/usr/bin/qemu-system-x86_64", host_architecture="x86_64", kvm_device=self.root / "missing-kvm")

    def test_rejects_disk_outside_size_bounds(self):
        self.disk.write_bytes(b"x")
        with self.assertRaises(VmSpecError):
            validate_spec(self.spec)

    def test_rejects_invalid_vm_id(self):
        with self.assertRaises(VmSpecError):
            validate_spec({**self.spec, "vm_id": "../host"})

    def test_rejects_missing_kernel(self):
        with self.assertRaises(VmSpecError):
            validate_spec({**self.spec, "kernel_path": str(self.root / "missing")})


if __name__ == "__main__":
    unittest.main()

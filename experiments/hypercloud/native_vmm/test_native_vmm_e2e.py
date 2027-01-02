#!/usr/bin/env python3
"""Capability-gated end-to-end qualification for the native VMM.

On a KVM-enabled host this exercises control QUERY -> VM create/destroy and
the native fixed guest PIO/MMIO -> HLT/exit path. On hosted runners without
usable /dev/kvm it verifies explicit, non-fabricated unavailability.
"""
import pathlib
import subprocess
import tempfile
import time
import unittest

from native_vmm_client import NativeVmmClient, NativeVmmError

ROOT = pathlib.Path(__file__).resolve().parent
KVM_CAP = 1 << 0


class NativeVmmEndToEndTests(unittest.TestCase):
    def test_control_to_guest_execution_or_explicit_kvm_skip(self):
        with tempfile.TemporaryDirectory() as tmp:
            socket_path = pathlib.Path(tmp) / "vmm.sock"
            server = subprocess.Popen(
                [str(ROOT / "build" / "mf-vmm-control"), "--serve", str(socket_path)],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            try:
                deadline = time.monotonic() + 5
                while not socket_path.exists() and time.monotonic() < deadline:
                    if server.poll() is not None:
                        stdout, stderr = server.communicate(timeout=1)
                        self.fail(f"VMM control server exited: {stdout} {stderr}")
                    time.sleep(0.02)
                self.assertTrue(socket_path.exists(), "VMM control socket did not start")

                client = NativeVmmClient(str(socket_path))
                info = client.query()
                self.assertGreaterEqual(info["max_memory_slots"], 1)
                kvm_available = bool(info["capabilities"] & KVM_CAP)

                if kvm_available:
                    vm_id = client.create_vm()
                    self.assertGreater(vm_id, 0)
                    import os
                    page = os.sysconf("SC_PAGE_SIZE")
                    token = client.allocate_ram(vm_id, page)
                    client.set_memory_slot(vm_id, 0, 0, page, token)
                    client.remove_memory_slot(vm_id, 0)
                    client.free_ram(vm_id, token)
                    client.destroy_vm(vm_id)
                    self.assertTrue(
                        self._run_native_guest(),
                        "KVM reported available but native guest did not complete")
                    print("MATRIXFLOW_NATIVE_VMM_E2E_PASS control=ok vm_lifecycle=ok guest=ok")
                else:
                    with self.assertRaises(NativeVmmError):
                        client.create_vm()
                    guest = subprocess.run(
                        [str(ROOT / "build" / "mf-vmm"), "--run"],
                        capture_output=True, text=True, timeout=10)
                    self.assertEqual(guest.returncode, 77, guest.stdout + guest.stderr)
                    self.assertIn("KVM_UNAVAILABLE", guest.stdout + guest.stderr)
                    print("MATRIXFLOW_NATIVE_VMM_E2E_LIMITED control=ok kvm=unavailable guest=not-executed")
            finally:
                if server.poll() is None:
                    server.terminate()
                try:
                    server.communicate(timeout=3)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.communicate(timeout=3)
            self.assertFalse(socket_path.exists(), "control socket leaked after shutdown")

    @staticmethod
    def _run_native_guest():
        result = subprocess.run(
            [str(ROOT / "build" / "mf-vmm"), "--run"],
            capture_output=True, text=True, timeout=20)
        output = result.stdout + result.stderr
        if result.returncode != 0:
            raise AssertionError(f"native guest failed ({result.returncode}): {output}")
        if "MATRIXFLOW_NATIVE_KVM_GUEST_PASS" not in output:
            raise AssertionError(f"native guest omitted pass marker: {output}")
        return True


if __name__ == "__main__":
    unittest.main(verbosity=2)

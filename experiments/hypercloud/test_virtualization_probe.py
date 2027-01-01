#!/usr/bin/env python3
import unittest

from virtualization_probe import classify_capability, PROBE_VERSION


class VirtualizationProbeTests(unittest.TestCase):
    def test_probe_version_is_stable_integer(self):
        self.assertEqual(PROBE_VERSION, 1)

    def test_kvm_takes_precedence_over_qemu(self):
        mode, reasons = classify_capability("x86_64", True, ["qemu-system-x86_64"])
        self.assertEqual(mode, "kvm")
        self.assertIn("accessible /dev/kvm character device", reasons)

    def test_kvm_without_qemu_is_not_vm_ready(self):
        mode, reasons = classify_capability("x86_64", True, [])
        self.assertEqual(mode, "unavailable")
        self.assertTrue(any("QEMU" in reason for reason in reasons))

    def test_x86_tcg_fallback(self):
        mode, reasons = classify_capability("x86_64", False, ["qemu-system-x86_64"])
        self.assertEqual(mode, "tcg")
        self.assertTrue(any("TCG" in reason for reason in reasons))

    def test_arm64_tcg_fallback(self):
        mode, _ = classify_capability("aarch64", False, ["qemu-system-aarch64"])
        self.assertEqual(mode, "tcg")

    def test_unavailable_without_emulator_or_kvm(self):
        mode, reasons = classify_capability("x86_64", False, [])
        self.assertEqual(mode, "unavailable")
        self.assertTrue(reasons)

    def test_unknown_architecture_is_unavailable(self):
        mode, reasons = classify_capability("riscv64", False, [])
        self.assertEqual(mode, "unavailable")
        self.assertTrue(any("not in" in reason for reason in reasons))


if __name__ == "__main__":
    unittest.main()

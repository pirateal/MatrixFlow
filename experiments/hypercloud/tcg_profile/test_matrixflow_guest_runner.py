import json
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest


SCRIPT = pathlib.Path(__file__).with_name("matrixflow_guest_runner.py")


class MatrixFlowGuestRunnerTests(unittest.TestCase):
    def test_qemu_tcg_backend_is_explicit_and_reports_no_kvm(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            qemu = root / "fake-qemu"
            guest = root / "guest.elf"
            guest.write_text("placeholder")
            qemu.write_text(
                "#!/usr/bin/env python3\n"
                "import sys\n"
                "print('GUEST_FALLBACK_OK ' + ' '.join(sys.argv[2:]))\n"
            )
            qemu.chmod(0o755)
            result = subprocess.run(
                [sys.executable, str(SCRIPT), "--backend", "qemu-tcg-user",
                 "--qemu", str(qemu), "--guest", str(guest), "--", "arg1", "arg2"],
                check=False, capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("GUEST_FALLBACK_OK arg1 arg2", result.stdout)
            report = json.loads(result.stdout.splitlines()[-1])
            self.assertEqual(report["backend"], "qemu-tcg-user")
            self.assertEqual(report["scope"], "linux-user-process")
            self.assertFalse(report["kvm_used"])
            self.assertEqual(report["status"], "PASS")

    def test_guest_nonzero_exit_is_propagated(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            qemu = root / "fake-qemu"
            guest = root / "guest.elf"
            guest.write_text("placeholder")
            qemu.write_text("#!/bin/sh\nexit 23\n")
            qemu.chmod(0o755)
            result = subprocess.run(
                [sys.executable, str(SCRIPT), "--backend", "qemu-tcg-user",
                 "--qemu", str(qemu), "--guest", str(guest)],
                check=False, capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 23)
            report = json.loads(result.stdout.splitlines()[-1])
            self.assertEqual(report["exit_code"], 23)
            self.assertEqual(report["status"], "GUEST_EXIT_NONZERO")


if __name__ == "__main__":
    unittest.main()

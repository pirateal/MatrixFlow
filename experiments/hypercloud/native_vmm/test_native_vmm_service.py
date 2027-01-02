#!/usr/bin/env python3
"""Static safety checks for the optional systemd/seccomp deployment profile."""
import pathlib
import unittest

ROOT = pathlib.Path(__file__).resolve().parent
UNIT = ROOT / "matrixflow-native-vmm.service"


class NativeVmmServiceProfileTests(unittest.TestCase):
    def test_service_runs_as_dedicated_unprivileged_account(self):
        text = UNIT.read_text()
        self.assertIn("User=matrixflow-vmm", text)
        self.assertIn("Group=matrixflow-vmm", text)
        self.assertIn("SupplementaryGroups=kvm", text)
        self.assertNotIn("User=root", text)
        self.assertIn("CapabilityBoundingSet=\n", text)
        self.assertIn("AmbientCapabilities=\n", text)

    def test_service_enforces_systemd_seccomp_and_no_new_privileges(self):
        text = UNIT.read_text()
        self.assertIn("NoNewPrivileges=yes", text)
        self.assertIn("SystemCallArchitectures=native", text)
        self.assertIn("SystemCallFilter=@system-service @network-io ioctl getitimer setitimer", text)
        self.assertIn("SystemCallErrorNumber=EPERM", text)

    def test_service_restricts_devices_filesystem_and_network(self):
        text = UNIT.read_text()
        self.assertIn("DevicePolicy=closed", text)
        self.assertIn("DeviceAllow=/dev/kvm rw", text)
        self.assertIn("RestrictAddressFamilies=AF_UNIX", text)
        self.assertIn("ProtectSystem=strict", text)
        self.assertIn("ProtectHome=yes", text)
        self.assertIn("PrivateTmp=yes", text)
        self.assertIn("RuntimeDirectory=matrixflow-vmm", text)
        self.assertIn("RuntimeDirectoryMode=0700", text)

    def test_service_uses_fixed_expected_control_endpoint(self):
        text = UNIT.read_text()
        self.assertIn("--serve /run/matrixflow-vmm/control.sock", text)
        self.assertIn("TimeoutStopSec=5", text)
        self.assertIn("LimitNOFILE=128", text)
        self.assertIn("TasksMax=32", text)


if __name__ == "__main__":
    unittest.main(verbosity=2)

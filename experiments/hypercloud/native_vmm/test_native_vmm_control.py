#!/usr/bin/env python3
import os
import pathlib
import socket
import subprocess
import tempfile
import time
import unittest

from native_vmm_client import NativeVmmClient, NativeVmmError

ROOT = pathlib.Path(__file__).resolve().parent

class NativeVmmControlTests(unittest.TestCase):
    def test_query_round_trip_and_socket_permissions(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = str(pathlib.Path(tmp) / "vmm.sock")
            proc = subprocess.Popen([str(ROOT / "build" / "mf-vmm-control"), "--serve", path],
                                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            try:
                deadline = time.monotonic() + 5
                while time.monotonic() < deadline and not os.path.exists(path):
                    if proc.poll() is not None:
                        self.fail("control server exited before creating socket")
                    time.sleep(0.02)
                self.assertTrue(os.path.exists(path), "control socket was not created")
                self.assertEqual(os.stat(path).st_mode & 0o777, 0o600)
                result = NativeVmmClient(path).query()
                self.assertEqual(result["max_memory_slots"], 32)
                self.assertTrue(result["capabilities"] & (1 << 3))
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=3)

    def test_missing_socket_fails_cleanly(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises((OSError, NativeVmmError)):
                NativeVmmClient(str(pathlib.Path(tmp) / "missing.sock")).query()

if __name__ == "__main__":
    unittest.main(verbosity=2)

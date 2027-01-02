#!/usr/bin/env python3
import os
import pathlib
import socket
import struct
import subprocess
import tempfile
import time
import unittest

from native_vmm_client import NativeVmmClient, NativeVmmError

ROOT = pathlib.Path(__file__).resolve().parent
REQUEST = struct.Struct("=IHHIIIIQQQ")
RESULT = struct.Struct("=IHHIIIIIIQQ")
MAGIC = 0x4D46564D
VERSION = 1

class NativeVmmControlTests(unittest.TestCase):
    def start_server(self, path):
        proc = subprocess.Popen([str(ROOT / "build" / "mf-vmm-control"), "--serve", str(path)],
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline and not path.exists():
            if proc.poll() is not None:
                stdout, stderr = proc.communicate(timeout=1)
                self.fail(f"control server exited early: {stdout} {stderr}")
            time.sleep(0.02)
        self.assertTrue(path.exists(), "control socket was not created")
        return proc

    @staticmethod
    def stop_server(proc):
        if proc.poll() is None:
            proc.terminate()
        try:
            proc.communicate(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.communicate(timeout=3)

    def test_query_round_trip_and_socket_permissions(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "vmm.sock"
            proc = self.start_server(path)
            try:
                self.assertEqual(os.stat(path).st_mode & 0o777, 0o600)
                result = NativeVmmClient(str(path)).query()
                self.assertEqual(result["max_memory_slots"], 32)
                self.assertTrue(result["capabilities"] & (1 << 3))
            finally:
                self.stop_server(proc)
            self.assertFalse(path.exists(), "graceful shutdown should unlink the owned socket")

    def test_lifecycle_command_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "vmm.sock"
            proc = self.start_server(path)
            try:
                # VM_CREATE is defined in the ABI but is not implemented by this
                # first control-plane milestone. It must return -ENOTSUP.
                request = REQUEST.pack(MAGIC, VERSION, 24, REQUEST.size, 2, 0, 0, 0, 0, 0)
                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
                    sock.settimeout(2)
                    sock.connect(str(path))
                    sock.sendall(request)
                    response = RESULT.unpack(NativeVmmClient._recv_exact(sock, RESULT.size))
                status = response[7] - (1 << 32) if response[7] >= (1 << 31) else response[7]
                self.assertEqual(status, -95)  # Linux ENOTSUP
            finally:
                self.stop_server(proc)

    def test_existing_path_is_not_replaced(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "occupied"
            path.write_text("leave this file alone")
            proc = subprocess.run([str(ROOT / "build" / "mf-vmm-control"), "--serve", str(path)],
                                  capture_output=True, text=True, timeout=3)
            self.assertNotEqual(proc.returncode, 0)
            self.assertEqual(path.read_text(), "leave this file alone")

    def test_missing_socket_fails_cleanly(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises((OSError, NativeVmmError)):
                NativeVmmClient(str(pathlib.Path(tmp) / "missing.sock")).query()

if __name__ == "__main__":
    unittest.main(verbosity=2)

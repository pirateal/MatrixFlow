#!/usr/bin/env python3
import os
import errno
import random
import pathlib
import socket
import struct
import subprocess
import tempfile
import time
import threading
import unittest

from native_vmm_client import NativeVmmClient, NativeVmmError

ROOT = pathlib.Path(__file__).resolve().parent
HEADER = struct.Struct("=IHHIIII")
REQUEST = struct.Struct("=IHHIIIIQQQ")
RESULT = struct.Struct("=IHHIIIIIIQQ")
MEMORY_SLOT = struct.Struct("=IHHIIIIQIIQQQ")
MAGIC = 0x4D46564D
VERSION = 2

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

    def test_python_client_encodes_control_managed_guest_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "client.sock"
            server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            server.bind(str(path))
            server.listen(1)
            observed = []
            def serve():
                conn, _ = server.accept()
                with conn:
                    raw = bytearray()
                    while len(raw) < REQUEST.size:
                        part = conn.recv(REQUEST.size - len(raw))
                        if not part:
                            raise AssertionError("client closed before full request")
                        raw.extend(part)
                    observed.append(REQUEST.unpack(raw))
                    conn.sendall(RESULT.pack(MAGIC, VERSION, 24, RESULT.size,
                                             12, 0, 0, 0, 0, 42, 2))
            thread = threading.Thread(target=serve)
            thread.start()
            try:
                result = NativeVmmClient(str(path)).run_demo_guest(77)
            finally:
                thread.join(timeout=3)
                server.close()
            self.assertFalse(thread.is_alive())
            self.assertEqual(result, {"value": 42, "exits": 2})
            fields = observed[0]
            self.assertEqual(fields[3], REQUEST.size)
            self.assertEqual(fields[4], 12)
            self.assertEqual(fields[7:], (77, 0, 0))

    def test_python_client_encodes_vm_scoped_memory_slot(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "client.sock"
            server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            server.bind(str(path))
            server.listen(1)
            observed = []
            def serve():
                conn, _ = server.accept()
                with conn:
                    raw = bytearray()
                    while len(raw) < MEMORY_SLOT.size:
                        part = conn.recv(MEMORY_SLOT.size - len(raw))
                        if not part:
                            raise AssertionError("client closed before full slot message")
                        raw.extend(part)
                    observed.append(MEMORY_SLOT.unpack(raw))
                    conn.sendall(RESULT.pack(MAGIC, VERSION, 24, RESULT.size,
                                             4, 0, 0, 0, 0, 0, 0))
            thread = threading.Thread(target=serve)
            thread.start()
            try:
                NativeVmmClient(str(path)).set_memory_slot(77, 3, 0x2000, 4096, 99)
            finally:
                thread.join(timeout=3)
                server.close()
            self.assertFalse(thread.is_alive())
            fields = observed[0]
            self.assertEqual(fields[3], MEMORY_SLOT.size)
            self.assertEqual(fields[4], 4)
            self.assertEqual(fields[7:], (77, 3, 0, 0x2000, 4096, 99))

    def test_python_client_encodes_managed_vcpu_lifecycle(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "client.sock"
            server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            server.bind(str(path))
            server.listen(3)
            observed = []
            def serve():
                replies = {6: (1, 0), 7: (42, 2), 8: (0, 0)}
                for _ in range(3):
                    conn, _ = server.accept()
                    with conn:
                        raw = bytearray()
                        while len(raw) < REQUEST.size:
                            part = conn.recv(REQUEST.size - len(raw))
                            if not part:
                                raise AssertionError("client closed before full vCPU request")
                            raw.extend(part)
                        fields = REQUEST.unpack(raw)
                        observed.append(fields)
                        command = fields[4]
                        value0, value1 = replies[command]
                        conn.sendall(RESULT.pack(MAGIC, VERSION, 24, RESULT.size,
                                                 command, 0, 0, 0, 0, value0, value1))
            thread = threading.Thread(target=serve)
            thread.start()
            try:
                client = NativeVmmClient(str(path))
                self.assertEqual(client.create_vcpu(77, 1), 1)
                self.assertEqual(client.run_vcpu(77, 1), {"value": 42, "exits": 2})
                client.stop_vcpu(77, 1)
            finally:
                thread.join(timeout=3)
                server.close()
            self.assertFalse(thread.is_alive())
            self.assertEqual([item[4] for item in observed], [6, 7, 8])
            self.assertTrue(all(item[7:] == (77, 1, 0) for item in observed))

    def test_query_round_trip_and_socket_permissions(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "vmm.sock"
            proc = self.start_server(path)
            try:
                self.assertEqual(os.stat(path).st_mode & 0o777, 0o600)
                result = NativeVmmClient(str(path)).query()
                self.assertEqual(result["max_memory_slots"], 32)
                self.assertTrue(result["capabilities"] & (1 << 3))
                self.assertTrue(result["capabilities"] & (1 << 6))
            finally:
                self.stop_server(proc)
            self.assertFalse(path.exists(), "graceful shutdown should unlink the owned socket")

    def test_vm_create_destroy_when_kvm_is_available(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "vmm.sock"
            proc = self.start_server(path)
            try:
                client = NativeVmmClient(str(path))
                kvm_available = bool(client.query()["capabilities"] & 1)
                if not kvm_available:
                    # Hosted runners commonly do not expose /dev/kvm. The
                    # service must fail cleanly rather than fabricate a VM.
                    with self.assertRaises(NativeVmmError):
                        client.create_vm()
                else:
                    vm_id = client.create_vm()
                    self.assertGreater(vm_id, 0)
                    page = os.sysconf("SC_PAGE_SIZE")
                    token = client.allocate_ram(vm_id, page)
                    self.assertGreater(token, 0)
                    client.set_memory_slot(vm_id, 0, 0, page, token)
                    with self.assertRaisesRegex(NativeVmmError, "status -17"):
                        client.set_memory_slot(vm_id, 0, page * 2, page, token)
                    with self.assertRaisesRegex(NativeVmmError, "status -16"):
                        client.free_ram(vm_id, token)
                    client.remove_memory_slot(vm_id, 0)
                    client.free_ram(vm_id, token)
                    with self.assertRaisesRegex(NativeVmmError, "status -2"):
                        client.free_ram(vm_id, token)
                    client.destroy_vm(vm_id)
                    with self.assertRaisesRegex(NativeVmmError, "status -2"):
                        client.destroy_vm(vm_id)
            finally:
                self.stop_server(proc)

    def test_destroy_unknown_vm_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "vmm.sock"
            proc = self.start_server(path)
            try:
                with self.assertRaisesRegex(NativeVmmError, "status -2"):
                    NativeVmmClient(str(path)).destroy_vm(0x7ffffffffffffffe)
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

    def test_shutdown_does_not_unlink_replacement_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "vmm.sock"
            proc = self.start_server(path)
            path.unlink()
            path.write_text("replacement belongs to another process")
            self.stop_server(proc)
            self.assertEqual(path.read_text(), "replacement belongs to another process")

    def test_protocol_rejects_malformed_frames_and_recovers(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "vmm.sock"
            proc = self.start_server(path)
            try:
                def exchange_raw(payload):
                    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
                        sock.settimeout(2)
                        sock.connect(str(path))
                        sock.sendall(payload)
                        sock.shutdown(socket.SHUT_WR)
                        return sock.recv(RESULT.size)

                # Header declares a body size different from every supported
                # fixed-size command. The server must close without allocating
                # or waiting for attacker-controlled bytes.
                bad_size = HEADER.pack(MAGIC, VERSION, HEADER.size, 0xffffffff,
                                       9, 0, 0)
                self.assertEqual(exchange_raw(bad_size), b"")

                # Correct frame size but invalid magic receives a structured
                # protocol error instead of reaching any KVM operation.
                bad_magic = REQUEST.pack(0, VERSION, HEADER.size, REQUEST.size,
                                         9, 0, 0, 0, 0, 0)
                raw = exchange_raw(bad_magic)
                self.assertEqual(len(raw), RESULT.size)
                fields = RESULT.unpack(raw)
                self.assertEqual(fields[7], (-errno.EPROTO) & 0xffffffff)

                # Unknown commands are rejected, and the daemon remains live.
                unknown = REQUEST.pack(MAGIC, VERSION, HEADER.size, REQUEST.size,
                                       0x7fffffff, 0, 0, 0, 0, 0)
                fields = RESULT.unpack(exchange_raw(unknown))
                self.assertEqual(fields[7], (-errno.ENOTSUP) & 0xffffffff)

                self.assertEqual(NativeVmmClient(str(path)).query()["max_memory_slots"], 32)
            finally:
                self.stop_server(proc)

    def test_protocol_deterministic_random_header_fuzz(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "vmm.sock"
            proc = self.start_server(path)
            rng = random.Random(0x4D46564D)
            try:
                for _ in range(128):
                    payload = rng.randbytes(HEADER.size)
                    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
                        sock.settimeout(2)
                        sock.connect(str(path))
                        sock.sendall(payload)
                        sock.shutdown(socket.SHUT_WR)
                        # A malformed frame may receive a protocol response
                        # or be closed, but must not wedge the single-client
                        # service or terminate it.
                        sock.recv(RESULT.size)
                self.assertEqual(NativeVmmClient(str(path)).query()["max_memory_slots"], 32)
                self.assertIsNone(proc.poll())
            finally:
                self.stop_server(proc)

    def test_missing_socket_fails_cleanly(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises((OSError, NativeVmmError)):
                NativeVmmClient(str(pathlib.Path(tmp) / "missing.sock")).query()


    def test_server_handles_fragmented_request_and_truncated_disconnect(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "vmm.sock"
            proc = self.start_server(path)
            try:
                query = REQUEST.pack(MAGIC, VERSION, HEADER.size, REQUEST.size,
                                     9, 0, 0, 0, 0, 0)
                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
                    sock.settimeout(2)
                    sock.connect(str(path))
                    for byte in query:
                        sock.sendall(bytes((byte,)))
                    raw = bytearray()
                    while len(raw) < RESULT.size:
                        part = sock.recv(7)
                        if not part:
                            break
                        raw.extend(part)
                self.assertEqual(len(raw), RESULT.size)
                fields = RESULT.unpack(raw)
                self.assertEqual(fields[4], 9)
                self.assertEqual(fields[7], 0)
                self.assertEqual(fields[10], 32)

                # A peer that disconnects halfway through a fixed-size frame
                # must not terminate or wedge the single-client daemon.
                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
                    sock.settimeout(2)
                    sock.connect(str(path))
                    sock.sendall(query[:HEADER.size + 3])
                    sock.shutdown(socket.SHUT_WR)
                    self.assertEqual(sock.recv(RESULT.size), b"")
                self.assertIsNone(proc.poll())
                self.assertEqual(NativeVmmClient(str(path)).query()["max_memory_slots"], 32)
            finally:
                self.stop_server(proc)


    def test_python_client_encodes_bounded_guest_ram_write(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "ram-write.sock"
            server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            server.bind(str(path))
            server.listen(1)
            observed = []
            def serve():
                conn, _ = server.accept()
                with conn:
                    raw = bytearray()
                    expected_size = 56 + 4096
                    while len(raw) < expected_size:
                        part = conn.recv(expected_size - len(raw))
                        if not part:
                            raise AssertionError("client closed before full RAM-write frame")
                        raw.extend(part)
                    observed.append(bytes(raw))
                    conn.sendall(RESULT.pack(MAGIC, VERSION, 24, RESULT.size,
                                             13, 0, 0, 0, 0, 5, 0))
            thread = threading.Thread(target=serve)
            thread.start()
            payload = b"guest"
            try:
                written = NativeVmmClient(str(path)).write_ram(77, 99, 4096, payload)
            finally:
                thread.join(timeout=3)
                server.close()
            self.assertFalse(thread.is_alive())
            self.assertEqual(written, len(payload))
            frame = observed[0]
            fields = struct.unpack("=IHHIIIIQQQII", frame[:56])
            self.assertEqual(fields, (MAGIC, VERSION, 24, 4152, 13, 0, 0,
                                      77, 99, 4096, len(payload), 0))
            self.assertEqual(frame[56:56 + len(payload)], payload)
            self.assertEqual(frame[56 + len(payload):], bytes(4096 - len(payload)))

    def test_python_client_load_ram_chunks_and_advances_offsets(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "ram-load.sock"
            server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            server.bind(str(path))
            server.listen(3)
            observed = []
            def serve():
                for _ in range(3):
                    conn, _ = server.accept()
                    with conn:
                        raw = bytearray()
                        expected_size = 56 + 4096
                        while len(raw) < expected_size:
                            part = conn.recv(expected_size - len(raw))
                            if not part:
                                raise AssertionError("client closed before full RAM chunk")
                            raw.extend(part)
                        frame = bytes(raw)
                        fields = struct.unpack("=IHHIIIIQQQII", frame[:56])
                        observed.append((fields[9], fields[10], frame[56:56 + fields[10]]))
                        conn.sendall(RESULT.pack(MAGIC, VERSION, 24, RESULT.size,
                                                 13, 0, 0, 0, 0, fields[10], 0))
            thread = threading.Thread(target=serve)
            thread.start()
            payload = bytes((index % 251 for index in range(8193)))
            try:
                loaded = NativeVmmClient(str(path)).load_ram(77, 99, 123, payload)
            finally:
                thread.join(timeout=3)
                server.close()
            self.assertFalse(thread.is_alive())
            self.assertEqual(loaded, len(payload))
            self.assertEqual(observed, [
                (123, 4096, payload[:4096]),
                (4219, 4096, payload[4096:8192]),
                (8315, 1, payload[8192:]),
            ])

if __name__ == "__main__":
    unittest.main(verbosity=2)

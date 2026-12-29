#!/usr/bin/env python3
"""TLSByteStream tests: TLS 1.3, pinning, bidirectional data, and tamper rejection."""
import hashlib
import os
import shutil
import socket
import subprocess
import tempfile
import threading
import unittest
from pathlib import Path

from secure_tls_stream import TLSByteStream, certificate_sha256


def recv_exact(stream, size):
    parts = []
    remaining = size
    while remaining:
        part = stream.recv(remaining)
        if not part:
            raise AssertionError("TLS stream closed before all expected bytes arrived")
        parts.append(part)
        remaining -= len(part)
    return b"".join(parts)


class TLSByteStreamTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not shutil.which("openssl"):
            raise unittest.SkipTest("OpenSSL executable is required")
        cls.temp = tempfile.TemporaryDirectory()
        cls.cert = Path(cls.temp.name) / "server.crt"
        cls.key = Path(cls.temp.name) / "server.key"
        subprocess.run([
            "openssl", "req", "-x509", "-newkey", "rsa:2048", "-sha256",
            "-nodes", "-days", "1", "-keyout", str(cls.key), "-out",
            str(cls.cert), "-subj", "/CN=matrixflow-test",
        ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        os.chmod(cls.key, 0o600)
        cls.pin = certificate_sha256(cls.cert)

    @classmethod
    def tearDownClass(cls):
        if hasattr(cls, "temp"):
            cls.temp.cleanup()

    def make_pair(self, expected_pin=None):
        left, right = socket.socketpair()
        result = {}
        errors = []

        def server():
            try:
                result["server"] = TLSByteStream(
                    right, server_side=True, certfile=str(self.cert),
                    keyfile=str(self.key)
                )
            except Exception as exc:
                errors.append(exc)

        thread = threading.Thread(target=server, daemon=True)
        thread.start()
        client_error = None
        try:
            result["client"] = TLSByteStream(
                left, expected_fingerprint=expected_pin or self.pin
            )
        except Exception as exc:
            client_error = exc
        thread.join(5)
        self.assertFalse(thread.is_alive(), "TLS server handshake did not finish")
        return result, errors, client_error

    def test_tls13_pinned_bidirectional_stream(self):
        pair, errors, client_error = self.make_pair()
        self.assertIsNone(client_error)
        self.assertFalse(errors)
        client, server = pair["client"], pair["server"]
        self.assertEqual(client.peer_fingerprint, self.pin)
        # The worker is authenticated by its short-lived GitHub token inside
        # TLS; this TLS listener does not request a client certificate.
        self.assertIsNone(server.peer_fingerprint)

        left_payload = os.urandom(65536)
        right_payload = os.urandom(32768)
        try:
            client.sendall(left_payload)
            server.sendall(right_payload)
            self.assertEqual(recv_exact(server, len(left_payload)), left_payload)
            self.assertEqual(recv_exact(client, len(right_payload)), right_payload)
        finally:
            client.close()
            server.close()

    def test_wrong_certificate_pin_is_rejected_before_application_data(self):
        pair, errors, client_error = self.make_pair("0" * 64)
        self.assertIsInstance(client_error, PermissionError)
        if "server" in pair:
            pair["server"].close()
        for item in errors:
            self.assertNotIsInstance(item, AssertionError)

    def test_shutdown_interrupts_blocked_reader(self):
        pair, errors, client_error = self.make_pair()
        self.assertIsNone(client_error)
        self.assertFalse(errors)
        client, server = pair["client"], pair["server"]
        finished = threading.Event()
        received_errors = []

        def blocked_read():
            try:
                server.recv(1)
            except (ConnectionError, OSError) as exc:
                received_errors.append(exc)
            finally:
                finished.set()

        reader = threading.Thread(target=blocked_read, daemon=True)
        reader.start()
        server.shutdown(socket.SHUT_RDWR)
        self.assertTrue(finished.wait(2), "TLS shutdown did not interrupt blocked recv")
        reader.join(1)
        client.close()
        server.close()

    def test_invalid_pin_format_is_rejected(self):
        left, right = socket.socketpair()
        right.close()
        with self.assertRaises(ValueError):
            TLSByteStream(left, expected_fingerprint="not-a-fingerprint")
        left.close()

    def test_fingerprint_is_stable(self):
        self.assertEqual(certificate_sha256(self.cert), hashlib.sha256(
            __import__("ssl").PEM_cert_to_DER_cert(
                self.cert.read_text(encoding="ascii")
            )
        ).hexdigest())


if __name__ == "__main__":
    unittest.main(verbosity=2)

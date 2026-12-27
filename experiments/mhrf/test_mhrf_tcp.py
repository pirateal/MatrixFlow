#!/usr/bin/env python3
import socket
import sys
import unittest
from unittest.mock import mock_open, patch

import mhrf_tcp_worker as worker


class TCPFrameTests(unittest.TestCase):
    def test_framed_echo(self):
        srv, _ = worker.run_server("127.0.0.1", 0)
        port = srv.getsockname()[1]
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=3) as client:
                client.settimeout(3)
                payload = b"MatrixFlow" * 100
                worker.send_frame(client, payload)
                self.assertEqual(worker.recv_frame(client), payload)
        finally:
            srv.close()

    def test_multiple_frames_same_stream(self):
        srv, _ = worker.run_server("127.0.0.1", 0)
        port = srv.getsockname()[1]
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=3) as client:
                for payload in (b"a", b"bb", bytes(range(256))):
                    worker.send_frame(client, payload)
                    self.assertEqual(worker.recv_frame(client), payload)
        finally:
            srv.close()


class TCPQualificationExitTests(unittest.TestCase):
    def _argv(self):
        return [
            "mhrf_tcp_worker.py", "--role", "client",
            "--broker-url", "https://example.invalid",
            "--secret", "unit-test-only", "--worker-id", "test-client",
        ]

    @patch("builtins.open", new_callable=mock_open)
    @patch.object(worker, "benchmark", side_effect=TimeoutError("timed out"))
    @patch.object(worker, "auth_get", return_value={"peer": {
        "worker_id": "test-server", "architecture": "aarch64",
        "private_ip": "192.0.2.1", "port": 18516,
    }})
    def test_direct_tcp_failure_returns_nonzero(self, _auth, _benchmark, _open):
        with patch.object(sys, "argv", self._argv()):
            self.assertEqual(worker.main(), 2)

    @patch("builtins.open", new_callable=mock_open)
    @patch.object(worker, "benchmark", return_value={
        "latency": [], "bulk": [], "integrity": "sha256",
    })
    @patch.object(worker, "auth_get", return_value={"peer": {
        "worker_id": "test-server", "architecture": "aarch64",
        "private_ip": "192.0.2.1", "port": 18516,
    }})
    def test_direct_tcp_success_returns_zero(self, _auth, _benchmark, _open):
        with patch.object(sys, "argv", self._argv()):
            self.assertEqual(worker.main(), 0)


if __name__ == "__main__":
    unittest.main()

#!/usr/bin/env python3
"""Local loopback test of QUIC TLS validation and four bidirectional streams."""
import socket
import tempfile
import threading
import unittest
from pathlib import Path

from direct_quic_transport import (
    create_server_identity,
    make_quic_stream_auth_frame,
    quic_stream_auth_tag,
    run_quic_transport,
    verify_quic_stream_auth_frame,
)


class DirectQuicTransportTests(unittest.TestCase):
    def test_quic_stream_auth_tag_is_bound_to_session_and_stream(self):
        key = b"q" * 32
        frame = make_quic_stream_auth_frame(key, "run-1", 12)
        self.assertTrue(verify_quic_stream_auth_frame(frame, key, "run-1", 12))
        self.assertFalse(verify_quic_stream_auth_frame(frame, b"z" * 32, "run-1", 12))
        self.assertFalse(verify_quic_stream_auth_frame(frame, key, "run-2", 12))
        self.assertFalse(verify_quic_stream_auth_frame(frame, key, "run-1", 16))
        self.assertFalse(verify_quic_stream_auth_frame(frame[:-1], key, "run-1", 12))

    def test_pinned_tls_quic_echo_over_existing_sockets(self):
        with tempfile.TemporaryDirectory(prefix="mf-quic-test-") as temp:
            identity = create_server_identity("matrixflow-quic-test", temp)
            server_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            client_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            server_socket.bind(("127.0.0.1", 0))
            client_socket.bind(("127.0.0.1", 0))
            server_endpoint = server_socket.getsockname()
            server_result = {}
            server_errors = []

            def server():
                try:
                    server_result.update(run_quic_transport(
                        server_socket,
                        role="server",
                        session="local-quic-qualification",
                        auth_key=b"m" * 32,
                        server_name="matrixflow-quic-test",
                        certfile=identity["certfile"],
                        keyfile=identity["keyfile"],
                    ))
                except Exception as exc:
                    server_errors.append(exc)

            thread = threading.Thread(target=server, daemon=True)
            thread.start()
            try:
                client_result = run_quic_transport(
                    client_socket,
                    role="client",
                    session="local-quic-qualification",
                    auth_key=b"m" * 32,
                    peer_endpoint=server_endpoint,
                    server_name="matrixflow-quic-test",
                    ca_pem=identity["ca_pem"],
                )
                thread.join(10)
                self.assertFalse(thread.is_alive(), "QUIC server did not finish")
                self.assertFalse(server_errors, repr(server_errors))
                self.assertEqual(client_result["streams"], 4)
                self.assertEqual(server_result["streams"], 4)
                self.assertEqual(client_result["bytes_echoed"], 4 * 256 * 1024)
                self.assertEqual(server_result["bytes_received"], 4 * 256 * 1024)
                self.assertTrue(client_result["sha256_verified"])
                # Multiplexed QUIC streams may complete in a different
                # order on the server and client. Compare the complete digest
                # multiset rather than assuming stream completion order.
                self.assertEqual(
                    sorted(client_result["stream_sha256"]),
                    sorted(server_result["stream_sha256"]),
                )
                self.assertEqual(len(set(client_result["stream_sha256"])), 4)
                self.assertGreater(client_result["handshake_ms"], 0)
                self.assertGreater(client_result["ping_rtt_ms_p50"], 0)
            finally:
                client_socket.close()
                if thread.is_alive():
                    server_socket.close()
                    thread.join(2)


if __name__ == "__main__":
    unittest.main(verbosity=2)

#!/usr/bin/env python3
"""Local correctness test for MatrixFlow's multiplexed TCP stream prototype."""
import hashlib
import socket
import socketserver
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tcp_mux import MuxTunnel
import unittest

class MuxShutdownTests(unittest.TestCase):
    def test_graceful_shutdown_is_a_protocol_event_not_a_read_error(self):
        import contextlib
        import io
        left, right = socket.socketpair()
        local = MuxTunnel(left, heartbeat_interval=5)
        remote = MuxTunnel(right, heartbeat_interval=5)
        output = io.StringIO()
        try:
            with contextlib.redirect_stdout(output):
                local.close(graceful=True)
                self.assertTrue(remote._closed.wait(1))
                # Allow the reader to finish its shutdown branch.
                remote._reader.join(timeout=1)
            self.assertFalse(remote._reader.is_alive())
            self.assertNotIn("MUX_READ_ERROR", output.getvalue())
        finally:
            local.close()
            remote.close()




class UpperHandler(socketserver.BaseRequestHandler):
    def handle(self):
        while True:
            data = self.request.recv(32768)
            if not data:
                break
            self.request.sendall(data.upper())


server = socketserver.ThreadingTCPServer(("127.0.0.1", 0), UpperHandler)
server.daemon_threads = True
threading.Thread(target=server.serve_forever, daemon=True).start()
host, port = server.server_address
allowed = {(host, port)}


def connect_target(meta):
    target = (meta.get("host"), meta.get("port"))
    if target not in allowed:
        raise PermissionError("target not allowlisted")
    return socket.create_connection(target, timeout=5)


left_sock, right_sock = socket.socketpair()
worker = MuxTunnel(left_sock, on_open=connect_target, stream_id_start=2,
                    heartbeat_interval=0.05)
controller = MuxTunnel(right_sock, stream_id_start=1,
                       heartbeat_interval=0.05)

# Exercise idle-link heartbeats before opening any data streams.
threading.Event().wait(0.25)
assert not worker._closed.is_set() and not controller._closed.is_set(), \
    "idle heartbeat unexpectedly closed the tunnel"


def transfer(index):
    payload = (("matrixflow-stream-%02d-" % index).encode() +
               bytes(range(256)) * 1024)
    expected = payload.upper()
    stream = controller.open_stream({"host": host, "port": port})
    try:
        stream.settimeout(10)
        stream.sendall(payload)
        stream.shutdown(socket.SHUT_WR)
        chunks = []
        while True:
            part = stream.recv(32768)
            if not part:
                break
            chunks.append(part)
        actual = b"".join(chunks)
        assert actual == expected, "stream %d payload mismatch" % index
        assert hashlib.sha256(actual).digest() == hashlib.sha256(expected).digest()
        return len(payload), hashlib.sha256(actual).hexdigest()
    finally:
        stream.close()


try:
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(transfer, range(4)))
    assert len(results) == 4
    print("TCP_MUX_CONCURRENT_STREAMS_PASS", results)
finally:
    controller.close()
    worker.close()
    server.shutdown()
    server.server_close()

#!/usr/bin/env python3
"""Transfer a 16 MiB checkpoint through two authenticated reverse Mux links.

This is a local-process transport integration test. It verifies the existing
TLS + HMAC-authenticated worker fabric can carry a large checkpoint and return
a digest receipt. It does not claim that these subprocesses are independent
physical machines or that logical route promotion is already implemented.
"""
import hashlib
import json
import socket
import socketserver
import struct
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from tcp_mux_fabric import FabricController


STATE_BYTES = 16 * 1024 * 1024


class StateReceiver(socketserver.BaseRequestHandler):
    def handle(self):
        # The forwarder readiness probe may connect and close without sending
        # a checkpoint. Treat that clean empty close as a probe, while still
        # rejecting a genuinely truncated partial header.
        header = self._read_exact(8, allow_empty_close=True)
        if header is None:
            return
        size = struct.unpack("!Q", header)[0]
        if size != STATE_BYTES:
            raise ValueError("unexpected checkpoint size")
        digest = hashlib.sha256()
        remaining = size
        while remaining:
            chunk = self.request.recv(min(64 * 1024, remaining))
            if not chunk:
                raise ConnectionError("checkpoint stream ended early")
            digest.update(chunk)
            remaining -= len(chunk)
        receipt = json.dumps({
            "received_bytes": size,
            "sha256": digest.hexdigest(),
            "state_verified": True,
        }, separators=(",", ":")).encode()
        self.request.sendall(struct.pack("!I", len(receipt)) + receipt)

    def _read_exact(self, size, allow_empty_close=False):
        chunks = []
        received = 0
        while size:
            chunk = self.request.recv(size)
            if not chunk:
                if allow_empty_close and received == 0:
                    return None
                raise ConnectionError("truncated checkpoint header")
            chunks.append(chunk)
            received += len(chunk)
            size -= len(chunk)
        return b"".join(chunks)


class Sink(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True


class DrainHandler(socketserver.BaseRequestHandler):
    def handle(self):
        while self.request.recv(4096):
            pass


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def connect_forwarder(port, workers, timeout=10):
    """Wait for the listener and retain the first connection for real data."""
    deadline = time.monotonic() + timeout
    last_error = None
    while time.monotonic() < deadline:
        if any(process.poll() is not None for process in workers):
            raise RuntimeError("worker exited before forwarding was ready")
        try:
            return socket.create_connection(("127.0.0.1", port), timeout=0.5)
        except OSError as exc:
            last_error = exc
            time.sleep(0.05)
    raise TimeoutError(f"worker forwarder did not start: {last_error}")


def main():
    with tempfile.TemporaryDirectory() as td:
        cert, key = Path(td) / "cert.pem", Path(td) / "key.pem"
        subprocess.run([
            "openssl", "req", "-x509", "-newkey", "rsa:2048",
            "-keyout", str(key), "-out", str(cert), "-days", "1", "-nodes",
            "-subj", "/CN=localhost", "-addext",
            "subjectAltName=DNS:localhost,IP:127.0.0.1",
        ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        receiver = Sink(("127.0.0.1", 0), StateReceiver)
        source_sink = Sink(("127.0.0.1", 0), DrainHandler)
        for server in (receiver, source_sink):
            threading.Thread(target=server.serve_forever, daemon=True).start()

        receiver_ep = ("127.0.0.1", receiver.server_address[1])
        source_ep = ("127.0.0.1", source_sink.server_address[1])
        proxy_a, proxy_b = free_port(), free_port()
        while proxy_b == proxy_a:
            proxy_b = free_port()
        token = "handover-integration-" + "b7" * 32

        fabric = FabricController(
            "127.0.0.1", 0, token, str(cert), str(key),
            {
                ("worker-a", "worker-b"): {receiver_ep},
                ("worker-b", "worker-a"): {source_ep},
            },
        ).start()
        workers = []
        try:
            common = [
                sys.executable, str(ROOT / "tcp_mux_fabric.py"), "worker",
                "--controller", "127.0.0.1", "--port", str(fabric.address[1]),
                "--token", token, "--ca", str(cert), "--server-name", "localhost",
            ]
            a = subprocess.Popen(common + [
                "--node-id", "worker-a",
                "--allow-destination", f"{source_ep[0]}:{source_ep[1]}",
                "--listen-port", str(proxy_a),
                "--target-node", "worker-b",
                "--target-host", receiver_ep[0], "--target-port", str(receiver_ep[1]),
            ], cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
            workers.append(a)
            b = subprocess.Popen(common + [
                "--node-id", "worker-b",
                "--allow-destination", f"{receiver_ep[0]}:{receiver_ep[1]}",
                "--listen-port", str(proxy_b),
                "--target-node", "worker-a",
                "--target-host", source_ep[0], "--target-port", str(source_ep[1]),
            ], cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
            workers.append(b)

            if not fabric.wait_for_workers({"worker-a", "worker-b"}, timeout=15):
                raise TimeoutError("two authenticated workers did not connect")
            # A disposable readiness connection would be routed as a real
            # stream and rejected by the checkpoint receiver as a truncated
            # header. Retain the first connection for the actual checkpoint.
            stream = connect_forwarder(proxy_a, workers)
            # Deterministic payload makes the source digest reproducible.
            block = bytes((i * 31 + 7) % 256 for i in range(65536))
            state = block * (STATE_BYTES // len(block))
            expected_digest = hashlib.sha256(state).hexdigest()

            with stream:
                stream.settimeout(30)
                stream.sendall(struct.pack("!Q", len(state)))
                view = memoryview(state)
                while view:
                    sent = stream.send(view[:256 * 1024])
                    view = view[sent:]
                stream.shutdown(socket.SHUT_WR)
                receipt_size = struct.unpack("!I", stream.recv(4))[0]
                receipt_raw = bytearray()
                while len(receipt_raw) < receipt_size:
                    part = stream.recv(receipt_size - len(receipt_raw))
                    if not part:
                        raise ConnectionError("receipt stream closed early")
                    receipt_raw.extend(part)

            receipt = json.loads(receipt_raw)
            assert receipt["received_bytes"] == STATE_BYTES
            assert receipt["sha256"] == expected_digest
            assert receipt["state_verified"] is True
            print("AUTHENTICATED_MUX_CHECKPOINT_TRANSFER_PASS")
            print(f"bytes={STATE_BYTES}")
            print(f"sha256={expected_digest}")
            print("workers=2; transport=TLS1.3+HMAC+MuxTunnel")
        finally:
            for process in workers:
                process.terminate()
            for process in workers:
                try:
                    process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            fabric.close()
            receiver.shutdown()
            source_sink.shutdown()
            receiver.server_close()
            source_sink.server_close()


if __name__ == "__main__":
    main()

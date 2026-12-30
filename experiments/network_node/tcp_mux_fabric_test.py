#!/usr/bin/env python3
"""TLS reverse-link integration: two workers, controller routing, both directions.

Quick CI target: local-process transport proof, not a remote-runner claim.
"""
import hashlib
import socket
import socketserver
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from tcp_mux_fabric import FabricController, tune_tcp_socket


class UpperHandler(socketserver.BaseRequestHandler):
    def handle(self):
        chunks = []
        while True:
            data = self.request.recv(32768)
            if not data:
                break
            chunks.append(data)
        self.request.sendall(b"".join(chunks).upper())


class EchoServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def wait_for_listener(port, timeout=10):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                return
        except OSError:
            time.sleep(0.05)
    raise TimeoutError("worker local forwarder did not become ready")


def exercise(port, index):
    payload = (("MatrixFlow-remote-stream-%02d-" % index).encode()
               + bytes(range(256)) * 256)
    expected = payload.upper()
    with socket.create_connection(("127.0.0.1", port), timeout=8) as stream:
        stream.settimeout(15)
        stream.sendall(payload)
        stream.shutdown(socket.SHUT_WR)
        chunks = []
        while True:
            part = stream.recv(32768)
            if not part:
                break
            chunks.append(part)
    actual = b"".join(chunks)
    assert actual == expected, "payload mismatch for stream %d" % index
    digest = hashlib.sha256(actual).hexdigest()
    assert digest == hashlib.sha256(expected).hexdigest()
    return {"stream": index, "bytes": len(actual), "sha256": digest}


def test_low_latency_socket_options():
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    client = socket.create_connection(listener.getsockname())
    accepted, _ = listener.accept()
    try:
        tune_tcp_socket(accepted)
        assert accepted.getsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY) == 1
        assert accepted.getsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE) == 1
        print("TCP_NODELAY_AND_KEEPALIVE_PASS")
    finally:
        accepted.close()
        client.close()
        listener.close()


def main():
    test_low_latency_socket_options()
    with tempfile.TemporaryDirectory() as td:
        cert, key = Path(td) / "cert.pem", Path(td) / "key.pem"
        subprocess.run([
            "openssl", "req", "-x509", "-newkey", "rsa:2048",
            "-keyout", str(key), "-out", str(cert), "-days", "1", "-nodes",
            "-subj", "/CN=localhost", "-addext",
            "subjectAltName=DNS:localhost,IP:127.0.0.1",
        ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        echo_a = EchoServer(("127.0.0.1", 0), UpperHandler)
        echo_b = EchoServer(("127.0.0.1", 0), UpperHandler)
        for server in (echo_a, echo_b):
            threading.Thread(target=server.serve_forever, daemon=True).start()

        endpoint_a = ("127.0.0.1", echo_a.server_address[1])
        endpoint_b = ("127.0.0.1", echo_b.server_address[1])
        proxy_a, proxy_b = free_port(), free_port()
        while proxy_b == proxy_a:
            proxy_b = free_port()
        token = "integration-only-" + "a9" * 32
        fabric = FabricController(
            "127.0.0.1", 0, token, str(cert), str(key),
            {
                ("worker-a", "worker-b"): {endpoint_b},
                ("worker-b", "worker-a"): {endpoint_a},
            },
        ).start()
        controller_port = fabric.address[1]
        workers = []
        log_threads = []
        worker_logs = {"worker-a": [], "worker-b": []}

        def drain_worker(name, process):
            for line in process.stdout:
                line = line.rstrip()
                worker_logs[name].append(line)
                print(f"[{name}] {line}", flush=True)

        try:
            common = [
                sys.executable, str(ROOT / "tcp_mux_fabric.py"), "worker",
                "--controller", "127.0.0.1", "--port", str(controller_port),
                "--token", token, "--ca", str(cert), "--server-name", "localhost",
            ]
            worker_a = subprocess.Popen(common + [
                "--node-id", "worker-a",
                "--allow-destination", f"{endpoint_a[0]}:{endpoint_a[1]}",
                "--listen-port", str(proxy_a),
                "--target-node", "worker-b",
                "--target-host", endpoint_b[0], "--target-port", str(endpoint_b[1]),
            ], cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            workers.append(worker_a)
            log_threads.append(threading.Thread(
                target=drain_worker, args=("worker-a", worker_a), daemon=True
            ))
            log_threads[-1].start()
            worker_b = subprocess.Popen(common + [
                "--node-id", "worker-b",
                "--allow-destination", f"{endpoint_b[0]}:{endpoint_b[1]}",
                "--listen-port", str(proxy_b),
                "--target-node", "worker-a",
                "--target-host", endpoint_a[0], "--target-port", str(endpoint_a[1]),
            ], cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            workers.append(worker_b)
            log_threads.append(threading.Thread(
                target=drain_worker, args=("worker-b", worker_b), daemon=True
            ))
            log_threads[-1].start()

            assert fabric.wait_for_workers({"worker-a", "worker-b"}, timeout=15), \
                "both authenticated workers did not connect"
            wait_for_listener(proxy_a)
            wait_for_listener(proxy_b)

            # Four concurrent full-duplex TCP streams, initiated in both directions.
            jobs = [(proxy_a, 0), (proxy_a, 1), (proxy_b, 2), (proxy_b, 3)]
            try:
                with ThreadPoolExecutor(max_workers=4) as pool:
                    results = list(pool.map(lambda item: exercise(*item), jobs))
            except Exception:
                print("WORKER_LOG_CAPTURE", worker_logs, flush=True)
                raise
            assert len(results) == 4
            print("TLS_REVERSE_MUX_TWO_WORKER_PASS")
            print("BIDIRECTIONAL_WORKER_TCP_PASS")
            print("FOUR_CONCURRENT_REMOTE_STREAMS_PASS", results)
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
            echo_a.shutdown()
            echo_b.shutdown()
            echo_a.server_close()
            echo_b.server_close()


if __name__ == "__main__":
    main()

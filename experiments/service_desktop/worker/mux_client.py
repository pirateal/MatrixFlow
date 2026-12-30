#!/usr/bin/env python3
"""Worker-side persistent Mux API transport and loopback HTTP proxy."""
import hashlib
import hmac
import json
import socket
import socketserver
import ssl
import struct
import threading
import time
import urllib.error
import urllib.request
import sys
from pathlib import Path

try:
    from tcp_mux import MuxTunnel
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "experiments" / "network_node"))
    from tcp_mux import MuxTunnel


MAX_HANDSHAKE = 8192


def _recv_exact(sock, size):
    chunks = []
    while size:
        part = sock.recv(size)
        if not part:
            raise ConnectionError("Mux handshake closed")
        chunks.append(part)
        size -= len(part)
    return b"".join(chunks)


def _send_json(sock, value):
    raw = json.dumps(value, separators=(",", ":")).encode("utf-8")
    if not raw or len(raw) > MAX_HANDSHAKE:
        raise ValueError("invalid Mux handshake frame")
    sock.sendall(struct.pack("!I", len(raw)) + raw)


def _recv_json(sock):
    size = struct.unpack("!I", _recv_exact(sock, 4))[0]
    if size < 2 or size > MAX_HANDSHAKE:
        raise ValueError("invalid Mux handshake length")
    return json.loads(_recv_exact(sock, size))


def worker_proof(credential, nonce, worker_id):
    message = b"matrixflow-service-desktop-mux-v1\0" + nonce.encode() + b"\0" + worker_id.encode()
    return hmac.new(credential.encode(), message, hashlib.sha256).hexdigest()


class WorkerMuxClient:
    def __init__(self, controller, port, worker_id, credential, ca_file, server_name=None, ollama_host="127.0.0.1", ollama_port=11434):
        self.controller, self.port = controller, int(port)
        self.worker_id, self.credential = worker_id, credential
        self.ca_file, self.server_name = ca_file, server_name or controller
        self.ollama_host, self.ollama_port = ollama_host, int(ollama_port)
        self.mux = None
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self.thread.start()
        return self

    @staticmethod
    def _echo_peer_stream(endpoint):
        try:
            while True:
                data = endpoint.recv(65536)
                if not data:
                    return
                endpoint.sendall(data)
        except OSError:
            pass
        finally:
            endpoint.close()

    def _open_worker_service(self, metadata):
        if metadata == {"kind": "ollama_api", "version": 1}:
            upstream = socket.create_connection((self.ollama_host, self.ollama_port), timeout=5)
            upstream.settimeout(None)
            return upstream
        if metadata == {
            "kind": "matrixflow_peer_service",
            "service": "matrixflow_echo",
            "version": 1,
        }:
            local_end, echo_end = socket.socketpair()
            threading.Thread(target=self._echo_peer_stream, args=(echo_end,), daemon=True).start()
            return local_end
        raise PermissionError("worker Mux service is not allowlisted")

    def _run(self):
        while not self.stop.is_set():
            raw = None
            mux = None
            try:
                raw = socket.create_connection((self.controller, self.port), timeout=15)
                raw.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
                context = ssl.create_default_context(cafile=self.ca_file)
                context.minimum_version = ssl.TLSVersion.TLSv1_3
                tls = context.wrap_socket(raw, server_hostname=self.server_name)
                challenge = _recv_json(tls)
                if challenge.get("type") != "challenge" or not isinstance(challenge.get("nonce"), str):
                    raise PermissionError("controller Mux challenge invalid")
                _send_json(tls, {
                    "type": "hello", "worker_id": self.worker_id,
                    "nonce": challenge["nonce"],
                    "proof": worker_proof(self.credential, challenge["nonce"], self.worker_id),
                    "credential": self.credential,
                })
                welcome = _recv_json(tls)
                if welcome != {"type": "welcome", "worker_id": self.worker_id}:
                    raise PermissionError("controller rejected worker Mux session")
                tls.settimeout(None)
                mux = MuxTunnel(tls, on_open=self._open_worker_service, stream_id_start=2)
                self.mux = mux
                while not self.stop.is_set() and not mux._closed.wait(0.25):
                    pass
            except (OSError, ssl.SSLError, ValueError, PermissionError, ConnectionError) as exc:
                if not self.stop.is_set():
                    print("SERVICE_DESKTOP_MUX_RECONNECT", type(exc).__name__, str(exc)[:160], flush=True)
            finally:
                if self.mux is mux:
                    self.mux = None
                if mux is not None:
                    mux.close()
            self.stop.wait(2)

    def set_credential(self, credential):
        if not isinstance(credential, str) or len(credential) < 32:
            raise ValueError("worker Mux credential is invalid")
        self.credential = credential
        mux = self.mux
        if mux is not None:
            mux.close()

    def open_peer_stream(self, target_worker_id, service="matrixflow_echo", timeout=10):
        """Open a named service on another authenticated worker via the controller."""
        if (not isinstance(target_worker_id, str) or not target_worker_id
                or len(target_worker_id) > 96
                or not all(ch.isalnum() or ch in "._-" for ch in target_worker_id)):
            raise ValueError("invalid target worker identity")
        if service not in ("matrixflow_echo", "ollama_api"):
            raise PermissionError("peer service is not allowlisted")
        if target_worker_id == self.worker_id:
            raise ValueError("a worker cannot route a peer stream to itself")
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline and not self.stop.is_set():
            mux = self.mux
            if mux is not None and not mux._closed.is_set():
                try:
                    return mux.open_stream({
                        "kind": "peer_route",
                        "version": 1,
                        "target_worker_id": target_worker_id,
                        "service": service,
                    }, timeout=max(0.1, deadline - time.monotonic()))
                except (OSError, ConnectionError, TimeoutError):
                    pass
            time.sleep(0.1)
        raise ConnectionError("MatrixFlow peer route is unavailable")

    def open_api_stream(self, timeout=10):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline and not self.stop.is_set():
            mux = self.mux
            if mux is not None and not mux._closed.is_set():
                try:
                    return mux.open_stream({"kind": "service_desktop_api", "version": 1}, timeout=timeout)
                except (OSError, ConnectionError, TimeoutError):
                    pass
            time.sleep(0.1)
        raise ConnectionError("MatrixFlow controller Mux is unavailable")

    def close(self):
        self.stop.set()
        mux = self.mux
        if mux is not None:
            mux.close()
        self.thread.join(timeout=3)


def relay_bidirectional(left, right):
    import select
    try:
        while True:
            readable, _, _ = select.select([left, right], [], [], 30)
            if not readable:
                continue
            for source, target in ((left, right), (right, left)):
                if source not in readable:
                    continue
                data = source.recv(65536)
                if not data:
                    return
                target.sendall(data)
    except OSError:
        pass
    finally:
        left.close()
        right.close()


class WorkerMuxHTTPProxy:
    """Loopback-only TCP proxy; each accepted HTTP connection uses one Mux stream."""
    def __init__(self, client, bind="127.0.0.1", port=18777):
        self.client = client
        self.bind, self.port = bind, int(port)
        self.server = None
        self.thread = None

    def start(self):
        owner = self
        class Server(socketserver.ThreadingTCPServer):
            allow_reuse_address = True
            daemon_threads = True
            block_on_close = False
        class Handler(socketserver.BaseRequestHandler):
            def handle(self):
                stream = owner.client.open_api_stream(timeout=20)
                relay_bidirectional(self.request, stream)
        self.server = Server((self.bind, self.port), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        return self

    @property
    def address(self):
        return self.server.server_address

    def close(self):
        if self.server is not None:
            self.server.shutdown()
            self.server.server_close()

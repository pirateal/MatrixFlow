#!/usr/bin/env python3
"""Authenticated MatrixFlow Mux bridge for worker-to-controller API traffic."""
import hashlib
import hmac
import json
import secrets
import socket
import socketserver
import ssl
import struct
import threading
import sys
from pathlib import Path

from sqlalchemy import select

from models import Worker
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


def validate_worker_credential(session_factory, worker_id, credential, enrollment_token=None):
    if not isinstance(worker_id, str) or not worker_id or len(worker_id) > 96:
        return False
    if not isinstance(credential, str) or len(credential) > 256:
        return False
    if enrollment_token and len(credential) >= 24 and hmac.compare_digest(credential, enrollment_token):
        return True
    if len(credential) < 32:
        return False
    with session_factory() as db:
        row = db.get(Worker, worker_id)
        if row is None or not row.worker_token_hash:
            return False
        return hmac.compare_digest(row.worker_token_hash, hashlib.sha256(credential.encode()).hexdigest())


class MuxBridgeServer:
    """TLS listener; worker OPEN requests can reach only the local controller API."""

    def __init__(self, bind, port, certfile, keyfile, session_factory,
                 api_host="127.0.0.1", api_port=8000, enrollment_token=None):
        self.session_factory = session_factory
        self.api_host, self.api_port = api_host, int(api_port)
        self.enrollment_token = enrollment_token
        self.context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        self.context.minimum_version = ssl.TLSVersion.TLSv1_3
        self.context.load_cert_chain(certfile, keyfile)
        self.sessions = {}
        self.lock = threading.RLock()
        self.bridge = self

        class Server(socketserver.ThreadingTCPServer):
            allow_reuse_address = True
            daemon_threads = True
            block_on_close = False

        class Handler(socketserver.BaseRequestHandler):
            def handle(self):
                self.server.bridge.handle_worker(self.request)

        self.server = Server((bind, int(port)), Handler)
        self.server.bridge = self
        self.thread = None

    @property
    def address(self):
        return self.server.server_address

    def start(self):
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        return self

    def _open_api(self, metadata):
        if metadata != {"kind": "service_desktop_api", "version": 1}:
            raise PermissionError("only the controller API stream is permitted")
        upstream = socket.create_connection((self.api_host, self.api_port), timeout=5)
        upstream.settimeout(None)
        return upstream

    def handle_worker(self, raw):
        tls = None
        mux = None
        worker_id = None
        try:
            tls = self.context.wrap_socket(raw, server_side=True)
            tls.settimeout(10)
            challenge_nonce = secrets.token_hex(32)
            _send_json(tls, {"type": "challenge", "nonce": challenge_nonce})
            hello = _recv_json(tls)
            worker_id = hello.get("worker_id")
            nonce = hello.get("nonce")
            proof = hello.get("proof")
            credential = hello.get("credential")
            if (hello.get("type") != "hello" or nonce != challenge_nonce
                    or not isinstance(proof, str)
                    or not validate_worker_credential(self.session_factory, worker_id, credential, self.enrollment_token)
                    or not hmac.compare_digest(proof, worker_proof(credential, nonce, worker_id))):
                raise PermissionError("worker Mux authentication failed")
            _send_json(tls, {"type": "welcome", "worker_id": worker_id})
            tls.settimeout(None)
            mux = MuxTunnel(tls, on_open=self._open_api, stream_id_start=1)
            with self.lock:
                previous = self.sessions.get(worker_id)
                self.sessions[worker_id] = mux
            if previous is not None:
                previous.close()
            while not mux._closed.wait(0.25):
                pass
        except (OSError, ssl.SSLError, ValueError, KeyError, PermissionError, ConnectionError) as exc:
            print("SERVICE_DESKTOP_MUX_CLOSED", worker_id, type(exc).__name__, str(exc)[:160], flush=True)
        finally:
            if mux is not None:
                mux.close()
            elif tls is not None:
                try:
                    tls.close()
                except OSError:
                    pass
            with self.lock:
                if self.sessions.get(worker_id) is mux:
                    self.sessions.pop(worker_id, None)

    def has_worker(self, worker_id):
        with self.lock:
            mux = self.sessions.get(worker_id)
        return bool(mux is not None and not mux._closed.is_set())

    def open_worker_service(self, worker_id, metadata, timeout=10):
        if metadata != {"kind": "ollama_api", "version": 1}:
            raise PermissionError("controller Mux service is not allowlisted")
        with self.lock:
            mux = self.sessions.get(worker_id)
        if mux is None or mux._closed.is_set():
            raise ConnectionError("worker Mux session is unavailable")
        return mux.open_stream(metadata, timeout=timeout)

    def status(self):
        """Return non-secret listener and live-session state for the operator UI."""
        with self.lock:
            sessions = list(self.sessions.items())
        connected_workers = []
        negotiated_versions = set()
        for worker_id, mux in sessions:
            if mux is None or mux._closed.is_set():
                continue
            connected_workers.append(worker_id)
            try:
                version = mux.transport.version()
            except (OSError, AttributeError):
                version = None
            if version:
                negotiated_versions.add(version)
        return {
            "mux_enabled": True,
            "listener_state": "LISTENING",
            "transport": "MatrixFlow Mux over TLS",
            "tls_minimum_version": "TLSv1.3",
            "negotiated_tls_versions": sorted(negotiated_versions),
            "listener_port": int(self.address[1]),
            "connected_workers": sorted(connected_workers),
            "connected_count": len(connected_workers),
            "max_concurrent_open_streams_per_session": 64,
            "controller_routes": ["service_desktop_api"],
            "worker_services": ["ollama_api"],
            "routing_mode": "controller-relayed",
        }

    def close(self):
        self.server.shutdown()
        self.server.server_close()
        with self.lock:
            sessions = list(self.sessions.values())
            self.sessions.clear()
        for mux in sessions:
            mux.close()

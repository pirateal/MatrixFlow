#!/usr/bin/env python3
"""Authenticated MatrixFlow Mux bridge for worker-to-controller API traffic."""
import hashlib
import hmac
import json
import os
import select as socket_select
import secrets
import socket
import socketserver
import ssl
import struct
import threading
import time
import sys
from pathlib import Path
from datetime import datetime, timezone

from sqlalchemy import select

from models import Worker
from github_oidc import GitHubOIDCError, validate_github_actions_token
try:
    from tcp_mux import MuxTunnel
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "experiments" / "network_node"))
    from tcp_mux import MuxTunnel

MAX_HANDSHAKE = 8192
MAX_PEER_ROUTES = 128
MAX_PEER_ROUTES_PER_SOURCE = 16
PEER_ROUTE_SERVICES = frozenset(("matrixflow_echo", "ollama_api"))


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
    if not isinstance(credential, str) or len(credential) > MAX_HANDSHAKE:
        return False
    if enrollment_token and len(credential) >= 24 and hmac.compare_digest(credential, enrollment_token):
        return True
    if len(credential) < 32:
        return False
    with session_factory() as db:
        row = db.get(Worker, worker_id)
        if row is not None and row.worker_token_hash:
            if hmac.compare_digest(row.worker_token_hash, hashlib.sha256(credential.encode()).hexdigest()):
                return True
    if os.getenv("MATRIXFLOW_GITHUB_OIDC_ENABLED", "false").lower() != "true":
        return False
    try:
        validate_github_actions_token(credential, worker_id)
        return True
    except GitHubOIDCError:
        return False


class MuxBridgeServer:
    """TLS listener for authenticated controller API and allowlisted peer streams."""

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
        self.active_peer_routes = 0
        self.peer_routes_opened = 0
        self.peer_routes_completed = 0
        self.peer_routes_failed = 0
        self.peer_route_bytes_source_to_target = 0
        self.peer_route_bytes_target_to_source = 0
        self.peer_route_last_duration_seconds = 0.0
        self.peer_routes_by_source = {}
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

    def _target_service_allowed(self, worker_id, service):
        """Require a fresh worker heartbeat and explicit capability advertisement."""
        with self.session_factory() as db:
            worker = db.get(Worker, worker_id)
            if worker is None or worker.state != "ONLINE":
                return False
            seen = worker.last_seen_at
            if seen.tzinfo is None:
                seen = seen.replace(tzinfo=timezone.utc)
            if (datetime.now(timezone.utc) - seen).total_seconds() > 90:
                return False
            capabilities = worker.capabilities or {}
            services = capabilities.get("peer_services", [])
            return isinstance(services, list) and service in services

    def _open_worker_route(self, source_worker_id, metadata):
        """Resolve only authenticated worker IDs and fixed named services."""
        if metadata == {"kind": "service_desktop_api", "version": 1}:
            return self._open_api(metadata)
        if (not isinstance(metadata, dict)
                or set(metadata) != {"kind", "version", "target_worker_id", "service"}
                or metadata.get("kind") != "peer_route"
                or metadata.get("version") != 1):
            raise PermissionError("invalid MatrixFlow peer route request")
        target_worker_id = metadata.get("target_worker_id")
        service = metadata.get("service")
        if (not isinstance(target_worker_id, str) or not target_worker_id
                or len(target_worker_id) > 96 or target_worker_id == source_worker_id):
            raise PermissionError("invalid or self-directed peer route")
        if service not in PEER_ROUTE_SERVICES:
            raise PermissionError("peer service is not allowlisted")
        if not self._target_service_allowed(target_worker_id, service):
            raise PermissionError("target worker has not advertised this service in a fresh heartbeat")
        with self.lock:
            source_mux = self.sessions.get(source_worker_id)
            target_mux = self.sessions.get(target_worker_id)
            source_count = self.peer_routes_by_source.get(source_worker_id, 0)
            if source_mux is None or source_mux._closed.is_set():
                raise ConnectionError("source worker Mux session is unavailable")
            if target_mux is None or target_mux._closed.is_set():
                raise ConnectionError("target worker Mux session is unavailable")
            if self.active_peer_routes >= MAX_PEER_ROUTES:
                raise ConnectionError("MatrixFlow peer route capacity is full")
            if source_count >= MAX_PEER_ROUTES_PER_SOURCE:
                raise ConnectionError("source worker peer route quota is full")
            self.active_peer_routes += 1
            self.peer_routes_by_source[source_worker_id] = source_count + 1
        try:
            if service == "ollama_api":
                target_metadata = {"kind": "ollama_api", "version": 1}
            else:
                target_metadata = {
                    "kind": "matrixflow_peer_service",
                    "service": "matrixflow_echo",
                    "version": 1,
                }
            remote_stream = target_mux.open_stream(target_metadata, timeout=10)
            local_end, relay_end = socket.socketpair()
            with self.lock:
                self.peer_routes_opened += 1
            relay_thread = threading.Thread(
                target=self._relay_peer_route,
                args=(relay_end, remote_stream, source_worker_id),
                daemon=True,
            )
            try:
                relay_thread.start()
            except RuntimeError:
                local_end.close()
                relay_end.close()
                remote_stream.close()
                raise
            return local_end
        except Exception:
            with self.lock:
                self.active_peer_routes = max(0, self.active_peer_routes - 1)
                remaining = self.peer_routes_by_source.get(source_worker_id, 1) - 1
                if remaining > 0:
                    self.peer_routes_by_source[source_worker_id] = remaining
                else:
                    self.peer_routes_by_source.pop(source_worker_id, None)
            raise

    def _relay_peer_route(self, left, right, source_worker_id):
        source_to_target = 0
        target_to_source = 0
        started = time.monotonic()
        failed = False
        try:
            while True:
                readable, _, _ = socket_select.select([left, right], [], [], 30)
                if not readable:
                    continue
                for source, target in ((left, right), (right, left)):
                    if source not in readable:
                        continue
                    data = source.recv(65536)
                    if not data:
                        return
                    target.sendall(data)
                    if source is left:
                        source_to_target += len(data)
                    else:
                        target_to_source += len(data)
        except (OSError, ValueError) as exc:
            failed = True
            print("SERVICE_DESKTOP_PEER_RELAY_CLOSED", source_worker_id, type(exc).__name__, str(exc)[:160], flush=True)
        finally:
            for endpoint in (left, right):
                try:
                    endpoint.close()
                except OSError:
                    pass
            elapsed = max(0.0, time.monotonic() - started)
            with self.lock:
                self.active_peer_routes = max(0, self.active_peer_routes - 1)
                remaining = self.peer_routes_by_source.get(source_worker_id, 1) - 1
                if remaining > 0:
                    self.peer_routes_by_source[source_worker_id] = remaining
                else:
                    self.peer_routes_by_source.pop(source_worker_id, None)
                self.peer_route_bytes_source_to_target += source_to_target
                self.peer_route_bytes_target_to_source += target_to_source
                self.peer_route_last_duration_seconds = round(elapsed, 6)
                if failed:
                    self.peer_routes_failed += 1
                else:
                    self.peer_routes_completed += 1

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
            mux = MuxTunnel(
                tls,
                on_open=lambda metadata, source_id=worker_id: self._open_worker_route(source_id, metadata),
                stream_id_start=1,
            )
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
            "peer_route_services": sorted(PEER_ROUTE_SERVICES),
            "active_peer_routes": self.active_peer_routes,
            "peer_routes_opened": self.peer_routes_opened,
            "peer_routes_completed": self.peer_routes_completed,
            "peer_routes_failed": self.peer_routes_failed,
            "peer_route_bytes_source_to_target": self.peer_route_bytes_source_to_target,
            "peer_route_bytes_target_to_source": self.peer_route_bytes_target_to_source,
            "peer_route_last_duration_seconds": self.peer_route_last_duration_seconds,
            "max_concurrent_peer_routes": MAX_PEER_ROUTES,
            "max_peer_routes_per_source": MAX_PEER_ROUTES_PER_SOURCE,
        }

    def close(self):
        self.server.shutdown()
        self.server.server_close()
        with self.lock:
            sessions = list(self.sessions.values())
            self.sessions.clear()
        for mux in sessions:
            mux.close()

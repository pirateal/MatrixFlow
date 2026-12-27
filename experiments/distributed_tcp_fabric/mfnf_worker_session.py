"""Persistent outbound MFNF worker session primitives.

The worker always dials the coordinator; no inbound listener is required on
the worker. TLS provides transport confidentiality/integrity and the
registration proof binds a worker identity to the configured shared secret.
This module is transport plumbing, not production key provisioning.
"""
from __future__ import annotations
import hashlib
import hmac
import json
import socket
import ssl
import struct
import time
from dataclasses import dataclass

MAX_RECORD_BYTES = 8 * 1024 * 1024
PROTOCOL_VERSION = 1

class SessionError(Exception):
    pass

def registration_proof(secret: bytes, worker_id: str) -> str:
    return hmac.new(secret, ("register:" + worker_id).encode(), hashlib.sha256).hexdigest()

def send_record(sock, record):
    raw = json.dumps(record, separators=(",", ":"), sort_keys=True).encode()
    if not raw or len(raw) > MAX_RECORD_BYTES:
        raise SessionError("record size outside permitted bounds")
    sock.sendall(struct.pack("!I", len(raw)) + raw)

def recv_exact(sock, count):
    chunks = bytearray()
    while len(chunks) < count:
        part = sock.recv(count - len(chunks))
        if not part:
            raise EOFError("coordinator closed session")
        chunks.extend(part)
    return bytes(chunks)

def recv_record(sock):
    size = struct.unpack("!I", recv_exact(sock, 4))[0]
    if size == 0 or size > MAX_RECORD_BYTES:
        raise SessionError("invalid record length")
    try:
        value = json.loads(recv_exact(sock, size))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SessionError("invalid JSON record") from exc
    if not isinstance(value, dict):
        raise SessionError("record must be a JSON object")
    return value

@dataclass(frozen=True)
class WorkerConfig:
    coordinator_host: str
    coordinator_port: int
    worker_id: str
    shared_secret: bytes
    ca_file: str
    heartbeat_seconds: float = 10.0
    connect_timeout: float = 8.0

class WorkerSession:
    """One persistent, verified TLS session to a coordinator."""
    def __init__(self, config: WorkerConfig):
        self.config = config
        self.sock = None
        self.last_heartbeat = 0.0

    def connect(self):
        if not self.config.worker_id or not self.config.shared_secret:
            raise SessionError("worker identity and secret are required")
        context = ssl.create_default_context(cafile=self.config.ca_file)
        context.minimum_version = ssl.TLSVersion.TLSv1_2
        context.check_hostname = True
        context.verify_mode = ssl.CERT_REQUIRED
        raw = socket.create_connection(
            (self.config.coordinator_host, self.config.coordinator_port),
            timeout=self.config.connect_timeout)
        try:
            self.sock = context.wrap_socket(
                raw, server_hostname=self.config.coordinator_host)
            self.sock.settimeout(None)
            send_record(self.sock, {
                "kind": "register",
                "version": PROTOCOL_VERSION,
                "worker_id": self.config.worker_id,
                "auth": registration_proof(
                    self.config.shared_secret, self.config.worker_id),
            })
            reply = recv_record(self.sock)
            if reply.get("kind") != "registered" or reply.get("version") != PROTOCOL_VERSION:
                raise SessionError("coordinator rejected registration or protocol version")
            self.last_heartbeat = time.monotonic()
            return reply
        except Exception:
            self.close()
            raise

    def heartbeat_if_due(self, now=None):
        if self.sock is None:
            raise SessionError("worker is not connected")
        now = time.monotonic() if now is None else now
        if now - self.last_heartbeat >= self.config.heartbeat_seconds:
            send_record(self.sock, {"kind":"heartbeat", "worker_id":self.config.worker_id,
                                    "time_monotonic":now})
            self.last_heartbeat = now
            return True
        return False

    def receive(self):
        if self.sock is None:
            raise SessionError("worker is not connected")
        message = recv_record(self.sock)
        kind = message.get("kind")
        if kind not in ("task", "heartbeat_ack", "shutdown"):
            raise SessionError("unexpected coordinator message")
        if kind == "task":
            if not isinstance(message.get("task_id"), str) or not isinstance(message.get("tile"), dict):
                raise SessionError("malformed task message")
        return message

    def acknowledge(self, task_id, status="accepted"):
        if self.sock is None:
            raise SessionError("worker is not connected")
        if not task_id or status not in ("accepted", "completed", "failed"):
            raise SessionError("invalid task acknowledgement")
        send_record(self.sock, {"kind":"ack", "worker_id":self.config.worker_id,
                                "task_id":task_id, "status":status})

    def return_result(self, task_id, result):
        if self.sock is None:
            raise SessionError("worker is not connected")
        send_record(self.sock, {"kind":"result", "worker_id":self.config.worker_id,
                                "task_id":task_id, "result":result})

    def close(self):
        if self.sock is not None:
            try:
                self.sock.close()
            finally:
                self.sock = None

def reconnect_delay(attempt, base=0.5, maximum=30.0):
    """Capped exponential backoff with deterministic bounds for easy testing."""
    if attempt < 0:
        raise ValueError("attempt must be non-negative")
    return min(maximum, base * (2 ** min(attempt, 16)))

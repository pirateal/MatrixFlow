"""Local-first MFNF coordinator for persistent outbound worker sessions.

Workers dial outbound over TLS. The coordinator maintains authenticated sessions,
heartbeats, bounded task leases, acknowledgements and results. This is a
coordinator primitive; it deliberately does not bind publicly by default.
"""
from __future__ import annotations

import hmac
import socket
import socketserver
import ssl
import threading
import time
from dataclasses import dataclass, field

from mfnf_worker_session import (
    MAX_RECORD_BYTES, PROTOCOL_VERSION, SessionError,
    recv_record, registration_proof, send_record,
)

MAX_PENDING_TASKS = 256


@dataclass
class Worker:
    worker_id: str
    sock: ssl.SSLSocket
    send_lock: threading.Lock = field(default_factory=threading.Lock)
    connected_at: float = field(default_factory=time.monotonic)
    last_seen: float = field(default_factory=time.monotonic)


class Coordinator:
    """Threaded TLS coordinator; bind_host defaults to loopback for safety."""

    def __init__(self, shared_secret: bytes, tls_context: ssl.SSLContext,
                 bind_host: str = "127.0.0.1", port: int = 0,
                 max_pending: int = MAX_PENDING_TASKS):
        if not shared_secret:
            raise ValueError("shared_secret is required")
        if max_pending < 1:
            raise ValueError("max_pending must be positive")
        self.shared_secret = shared_secret
        self.tls_context = tls_context
        self.bind_host = bind_host
        self.port = port
        self.max_pending = max_pending
        self._workers: dict[str, Worker] = {}
        self._leases: dict[str, dict] = {}
        self._results: dict[str, dict] = {}
        self._condition = threading.Condition()
        self._pending = 0
        self._stopping = threading.Event()
        owner = self

        class Handler(socketserver.BaseRequestHandler):
            def handle(self):
                owner._handle(self.request)

        class Server(socketserver.ThreadingTCPServer):
            allow_reuse_address = True
            daemon_threads = True
            request_queue_size = 64

        self._server = Server((bind_host, port), Handler)
        self._server.socket = tls_context.wrap_socket(
            self._server.socket, server_side=True)
        self.port = self._server.server_address[1]
        self._thread = threading.Thread(target=self._server.serve_forever,
                                        name="mfnf-coordinator", daemon=True)

    def start(self):
        self._thread.start()
        return self

    def _handle(self, raw_sock):
        worker_id = None
        conn = None
        try:
            conn = raw_sock
            hello = recv_record(conn)
            if (hello.get("kind") != "register"
                    or hello.get("version") != PROTOCOL_VERSION
                    or not isinstance(hello.get("worker_id"), str)
                    or not hello["worker_id"]):
                raise SessionError("invalid worker registration")
            worker_id = hello["worker_id"]
            expected = registration_proof(self.shared_secret, worker_id)
            if not hmac.compare_digest(str(hello.get("auth", "")), expected):
                raise SessionError("worker authentication failed")
            worker = Worker(worker_id, conn)
            with self._condition:
                if worker_id in self._workers:
                    raise SessionError("worker identity already connected")
                self._workers[worker_id] = worker
                self._condition.notify_all()
            send_record(conn, {"kind": "registered", "version": PROTOCOL_VERSION,
                               "worker_id": worker_id})
            while not self._stopping.is_set():
                message = recv_record(conn)
                kind = message.get("kind")
                if message.get("worker_id") != worker_id:
                    raise SessionError("worker identity mismatch")
                with self._condition:
                    worker.last_seen = time.monotonic()
                    if kind == "heartbeat":
                        pass
                    elif kind == "ack":
                        lease = self._leases.get(message.get("task_id"))
                        if lease is None or lease["worker_id"] != worker_id:
                            raise SessionError("unknown task lease")
                        if message.get("status") not in ("accepted", "completed", "failed"):
                            raise SessionError("invalid acknowledgement status")
                        lease["ack"] = message["status"]
                    elif kind == "result":
                        lease = self._leases.get(message.get("task_id"))
                        if lease is None or lease["worker_id"] != worker_id:
                            raise SessionError("result does not match active lease")
                        result = message.get("result")
                        if not isinstance(result, dict):
                            raise SessionError("result must be an object")
                        self._results[message["task_id"]] = result
                        lease["completed_at"] = time.monotonic()
                        self._pending = max(0, self._pending - 1)
                    else:
                        raise SessionError("unsupported worker message")
                    self._condition.notify_all()
                if kind == "heartbeat":
                    with worker.send_lock:
                        send_record(conn, {"kind": "heartbeat_ack",
                                           "worker_id": worker_id})
        except (EOFError, OSError, ssl.SSLError, SessionError):
            pass
        finally:
            if worker_id is not None:
                with self._condition:
                    current = self._workers.get(worker_id)
                    if current is not None and current.sock is conn:
                        del self._workers[worker_id]
                    self._condition.notify_all()
            if conn is not None:
                try:
                    conn.close()
                except OSError:
                    pass

    def wait_for_workers(self, count: int, timeout: float = 10.0):
        deadline = time.monotonic() + timeout
        with self._condition:
            while len(self._workers) < count:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._condition.wait(remaining)
            return True

    def worker_ids(self):
        with self._condition:
            return sorted(self._workers)

    def dispatch(self, worker_id: str, task_id: str, tile: dict):
        if not task_id or not isinstance(tile, dict):
            raise ValueError("task_id and tile object are required")
        with self._condition:
            if task_id in self._leases:
                raise ValueError("task_id has already been leased")
            if self._pending >= self.max_pending:
                raise SessionError("coordinator task capacity reached")
            worker = self._workers.get(worker_id)
            if worker is None:
                raise SessionError("worker is not connected")
            lease = {"worker_id": worker_id, "created_at": time.monotonic(),
                     "ack": None}
            self._leases[task_id] = lease
            self._pending += 1
        try:
            with worker.send_lock:
                send_record(worker.sock, {"kind": "task", "task_id": task_id,
                                          "tile": tile})
        except Exception:
            with self._condition:
                self._pending = max(0, self._pending - 1)
                self._leases.pop(task_id, None)
            raise

    def wait_for_result(self, task_id: str, timeout: float = 10.0):
        deadline = time.monotonic() + timeout
        with self._condition:
            while task_id not in self._results:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("task result timed out")
                self._condition.wait(remaining)
            return self._results[task_id]

    def lease_status(self, task_id: str):
        with self._condition:
            lease = self._leases.get(task_id)
            return None if lease is None else dict(lease)

    def close(self):
        self._stopping.set()
        with self._condition:
            workers = list(self._workers.values())
        for worker in workers:
            try:
                with worker.send_lock:
                    send_record(worker.sock, {"kind": "shutdown"})
            except OSError:
                pass
            try:
                worker.sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        self._server.shutdown()
        self._server.server_close()
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)

    def __enter__(self):
        return self.start()

    def __exit__(self, *_):
        self.close()

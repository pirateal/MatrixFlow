#!/usr/bin/env python3
"""Open Distributed Computer: a small, recoverable TCP compute runtime.

Workers initiate outbound TCP connections to one coordinator. The coordinator
leases deterministic tasks, renews leases from worker heartbeats, verifies
results, and requeues work when a worker disappears. The wire protocol reuses
MatrixFlow's versioned, SHA-256-protected frame transport.
"""
from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import os
import re
import select
import socket
import struct
import subprocess
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
import sys
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from mf_tcp_protocol import (  # noqa: E402
    ACK, DONE, HEARTBEAT, HELLO, RESULT, TASK, TASK_REQUEST,
    MEMORY_ACK, MEMORY_GET, MEMORY_MISS, MEMORY_PUT, MEMORY_VALUE,
    SERVICE_DISCOVER, SERVICE_LIST, SERVICE_MISS,
    SERVICE_CALL, SERVICE_REQUEST, SERVICE_RESULT, SERVICE_ERROR,
    Frame, generate_fp4_pattern_into, recv_frame, send_frame,
    transform_fp4_packed_into,
)
from odc_memory import (
    ContentAddressedMemory,
    MemoryCapacityError,
    PersistentContentAddressedStore,
    WorkerObjectCache,
)

JSON = dict[str, Any]


def json_bytes(value: JSON) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")


def parse_json(payload: bytes) -> JSON:
    value = json.loads(payload.decode("utf-8"))
    if not isinstance(value, dict):
        raise ValueError("ODC message must be a JSON object")
    return value


def memory_bytes() -> int:
    """Best-effort physical-memory estimate using only the standard library."""
    try:
        return int(os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"))
    except (AttributeError, OSError, ValueError):
        return 0


def hash_batch(task: JSON) -> str:
    """Deterministic CPU task with a compact result suitable for remote checking."""
    if task.get("operation") != "sha256_batch":
        raise ValueError("unsupported operation")
    seed = bytes.fromhex(str(task["seed"]))
    count = int(task["count"])
    rounds = int(task["rounds"])
    if len(seed) != 32 or not 1 <= count <= 4096 or not 1 <= rounds <= 100_000:
        raise ValueError("task parameters are outside safe bounds")

    aggregate = hashlib.sha256()
    for index in range(count):
        value = hashlib.sha256(seed + index.to_bytes(8, "big")).digest()
        for _ in range(rounds - 1):
            value = hashlib.sha256(value).digest()
        aggregate.update(value)
    return aggregate.hexdigest()


def make_fp4_tasks(
    memory: ContentAddressedMemory | PersistentContentAddressedStore,
    total: int = 48,
    node_count: int = 65536,
    shared_input: bool = False,
) -> list[JSON]:
    """Seed immutable packed-FP4 inputs; optionally share one matrix across all tasks."""
    if total < 1 or not 1 <= node_count <= 8 * 1024 * 1024:
        raise ValueError("FP4 task count or node_count is outside supported limits")
    shared_key: str | None = None
    if shared_input:
        packed = bytearray((node_count + 1) // 2)
        generate_fp4_pattern_into(packed, node_count, seed=1)
        shared_key = memory.put(packed)

    tasks: list[JSON] = []
    for task_id in range(1, total + 1):
        if shared_key is None:
            packed = bytearray((node_count + 1) // 2)
            generate_fp4_pattern_into(packed, node_count, seed=task_id)
            input_key = memory.put(packed)
        else:
            input_key = shared_key
        tasks.append({
            "task_id": task_id,
            "operation": "fp4_transform",
            "input_key": input_key,
            "node_count": node_count,
        })
    return tasks


def make_demo_tasks(total: int = 48, count: int = 32, rounds: int = 512) -> list[JSON]:
    tasks: list[JSON] = []
    for task_id in range(1, total + 1):
        seed = hashlib.sha256(("odc-demo-task:" + str(task_id)).encode()).hexdigest()
        tasks.append({
            "task_id": task_id,
            "operation": "sha256_batch",
            "seed": seed,
            "count": count,
            "rounds": rounds,
        })
    return tasks


@dataclass
class TaskState:
    spec: JSON
    status: str = "queued"
    attempts: int = 0
    worker_id: int | None = None
    deadline: float = 0.0
    result: str | None = None


@dataclass
class WorkerState:
    worker_id: int
    conn: socket.socket
    metadata: JSON
    last_seen: float = field(default_factory=time.monotonic)
    busy_task: int | None = None
    send_lock: threading.Lock = field(default_factory=threading.Lock)


@dataclass
class PendingServiceCall:
    request_id: int
    provider_worker_id: int
    event: threading.Event = field(default_factory=threading.Event)
    result: JSON | None = None
    error: str | None = None


class ODCServer:
    """Coordinator-side task scheduler and worker connection manager."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 8771,
        tasks: list[JSON] | None = None,
        required_workers: int = 1,
        heartbeat_timeout: float = 12.0,
        lease_seconds: float = 20.0,
        auth_token: str | None = None,
        memory_store: ContentAddressedMemory | PersistentContentAddressedStore | None = None,
    ) -> None:
        task_list = tasks if tasks is not None else make_demo_tasks()
        ids = [int(item["task_id"]) for item in task_list]
        if not task_list or len(ids) != len(set(ids)):
            raise ValueError("tasks must be non-empty and have unique task_id values")
        if required_workers < 1 or heartbeat_timeout <= 0 or lease_seconds <= 0:
            raise ValueError("worker count and timeouts must be positive")

        self.host = host
        self.port = port
        self.required_workers = required_workers
        self.heartbeat_timeout = heartbeat_timeout
        self.lease_seconds = lease_seconds
        self.auth_token = auth_token
        self.memory = memory_store if memory_store is not None else ContentAddressedMemory()
        self.tasks = {int(item["task_id"]): TaskState(dict(item)) for item in task_list}
        self.pending = deque(ids)
        self.workers: dict[int, WorkerState] = {}
        self.worker_history: dict[int, JSON] = {}
        self.services: dict[str, dict[int, JSON]] = {}
        self.pending_service_calls: dict[int, PendingServiceCall] = {}
        self.next_service_call_id = 1
        self.service_call_timeout = 20.0
        self.minimum_workers_ready = False
        self.initial_wave_pending: set[int] = set()
        self.lock = threading.RLock()
        self.done = threading.Event()
        self.stopping = threading.Event()
        self.listener: socket.socket | None = None
        self.accept_thread: threading.Thread | None = None
        self.watchdog_thread: threading.Thread | None = None
        self.client_threads: list[threading.Thread] = []
        self.requeued = 0
        self.accepted_results = 0
        self.errors: list[str] = []

    def start(self) -> tuple[str, int]:
        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind((self.host, self.port))
        listener.listen(32)
        listener.settimeout(0.5)
        self.listener = listener
        self.host, self.port = listener.getsockname()[:2]
        self.accept_thread = threading.Thread(target=self._accept_loop, daemon=True)
        self.watchdog_thread = threading.Thread(target=self._watchdog_loop, daemon=True)
        self.accept_thread.start()
        self.watchdog_thread.start()
        return self.host, self.port

    def _accept_loop(self) -> None:
        assert self.listener is not None
        while not self.stopping.is_set():
            try:
                conn, _address = self.listener.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            thread = threading.Thread(target=self._handle_worker, args=(conn,), daemon=True)
            self.client_threads.append(thread)
            thread.start()

    def _handle_worker(self, conn: socket.socket) -> None:
        worker_id: int | None = None
        try:
            hello = recv_frame(conn)
            if hello.frame_type != HELLO:
                raise ValueError("first ODC frame must be HELLO")
            metadata = parse_json(hello.payload)
            if self.auth_token is not None and not hmac.compare_digest(
                str(metadata.get("auth_token", "")), self.auth_token
            ):
                raise PermissionError("worker authentication failed")
            worker_id = int(metadata["worker_id"])
            if not 1 <= worker_id <= 65535 or hello.peer_id != worker_id:
                raise ValueError("worker ID must match the frame peer ID")
            roles = metadata.get("roles", [])
            if not isinstance(roles, list) or not any(role in ("compute", "client", "service") for role in roles):
                raise ValueError("peer must advertise the compute or client role")
            raw_services = metadata.get("services", [])
            if not isinstance(raw_services, list):
                raise ValueError("HELLO services must be a list")
            normalized_services: list[JSON] = []
            for raw_service in raw_services:
                if isinstance(raw_service, str):
                    raw_service = {"name": raw_service}
                if not isinstance(raw_service, dict):
                    raise ValueError("service entry must be an object or a service name")
                service_name = str(raw_service.get("name", ""))
                if not re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", service_name):
                    raise ValueError("service name must contain 1..64 safe identifier characters")
                capabilities = raw_service.get("capabilities", [])
                if not isinstance(capabilities, list) or any(
                    not isinstance(value, str) or not value or len(value) > 64
                    for value in capabilities
                ):
                    raise ValueError("service capabilities must be short non-empty strings")
                normalized_services.append({
                    "name": service_name,
                    "version": str(raw_service.get("version", "1"))[:32],
                    "capabilities": sorted(set(capabilities)),
                })

            with self.lock:
                if worker_id in self.workers:
                    raise ValueError("worker ID is already connected")
                self.workers[worker_id] = WorkerState(worker_id, conn, metadata)
                self.worker_history[worker_id] = {
                    "worker_id": worker_id,
                    "node_id": str(metadata.get("node_id", metadata.get("hostname", worker_id))),
                    "hostname": str(metadata.get("hostname", "")),
                    "cpu_count": int(metadata.get("cpu_count", 0) or 0),
                    "host_cpu_count": int(metadata.get("host_cpu_count", metadata.get("cpu_count", 0)) or 0),
                    "roles": list(roles),
                    "services": [item["name"] for item in normalized_services],
                    "tasks_completed": 0,
                }
                for service in normalized_services:
                    self.services.setdefault(service["name"], {})[worker_id] = {
                        "worker_id": worker_id,
                        "node_id": str(metadata.get("node_id", metadata.get("hostname", worker_id))),
                        "hostname": str(metadata.get("hostname", "")),
                        "version": service["version"],
                        "capabilities": list(service["capabilities"]),
                    }
                compute_ids = {
                    peer_id for peer_id, peer in self.workers.items()
                    if "compute" in peer.metadata.get("roles", [])
                }
                if not self.minimum_workers_ready and len(compute_ids) >= self.required_workers:
                    self.minimum_workers_ready = True
                    # Give each compute slot already present one first-wave task.
                    self.initial_wave_pending = set(compute_ids)
                print(
                    "ODC_WORKER_JOIN",
                    worker_id,
                    "CPU",
                    metadata.get("cpu_count", 0),
                    "RAM_BYTES",
                    metadata.get("memory_bytes", 0),
                    flush=True,
                )

            while not self.stopping.is_set():
                frame = recv_frame(conn)
                if frame.peer_id != worker_id:
                    raise ValueError("frame peer ID changed within a worker session")

                if frame.frame_type == SERVICE_CALL:
                    if "client" not in self.workers[worker_id].metadata.get("roles", []):
                        raise PermissionError("only client sessions may invoke registered services")
                    response_type, response_payload = self._route_service_call(
                        worker_id, conn, frame
                    )
                    self._send_worker_frame(
                        worker_id, conn,
                        Frame(response_type, worker_id, frame.sequence, response_payload),
                    )

                elif frame.frame_type == SERVICE_RESULT:
                    response = parse_json(frame.payload)
                    request_id = int(response.get("request_id", -1))
                    with self.lock:
                        pending = self.pending_service_calls.get(request_id)
                        if pending is not None and pending.provider_worker_id == worker_id:
                            pending.result = response.get("result")
                            pending.error = str(response["error"]) if response.get("error") else None
                            pending.event.set()
                    # Late results after timeout are ignored; they cannot satisfy
                    # a subsequent call because each call has a unique request ID.

                elif frame.frame_type == SERVICE_DISCOVER:
                    request = parse_json(frame.payload)
                    service_name = str(request.get("service", ""))
                    if not re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", service_name):
                        raise ValueError("invalid service discovery name")
                    with self.lock:
                        providers = [
                            dict(provider)
                            for _, provider in sorted(self.services.get(service_name, {}).items())
                        ]
                    response_type = SERVICE_LIST if providers else SERVICE_MISS
                    self._send_worker_frame(
                        worker_id, conn,
                        Frame(response_type, worker_id, frame.sequence, json_bytes({
                            "service": service_name,
                            "providers": providers,
                        })),
                    )

                elif frame.frame_type == MEMORY_GET:
                    if len(frame.payload) != 32:
                        raise ValueError("MEMORY_GET must contain a 32-byte SHA-256 address")
                    digest = frame.payload.hex()
                    try:
                        payload = self.memory.get(digest)
                        self._send_worker_frame(
                            worker_id, conn,
                            Frame(MEMORY_VALUE, worker_id, frame.sequence, payload),
                        )
                    except KeyError:
                        self._send_worker_frame(
                            worker_id, conn,
                            Frame(MEMORY_MISS, worker_id, frame.sequence, frame.payload),
                        )

                elif frame.frame_type == MEMORY_PUT:
                    if len(frame.payload) < 32:
                        raise ValueError("MEMORY_PUT is missing its 32-byte content address")
                    digest = frame.payload[:32].hex()
                    payload = frame.payload[32:]
                    actual = self.memory.put(payload, expected_digest=digest)
                    self._send_worker_frame(
                        worker_id, conn,
                        Frame(MEMORY_ACK, worker_id, frame.sequence, bytes.fromhex(actual)),
                    )

                elif frame.frame_type == HEARTBEAT:
                    heartbeat = parse_json(frame.payload)
                    with self.lock:
                        worker = self.workers.get(worker_id)
                        if worker is None or worker.conn is not conn:
                            break
                        worker.last_seen = time.monotonic()
                        task_id = heartbeat.get("task_id")
                        if worker.busy_task is not None and task_id == worker.busy_task:
                            record = self.tasks[worker.busy_task]
                            if record.status == "running" and record.worker_id == worker_id:
                                record.deadline = time.monotonic() + self.lease_seconds

                elif frame.frame_type == TASK_REQUEST:
                    response_type, response = self._lease_next(worker_id)
                    self._send_worker_frame(
                        worker_id, conn,
                        Frame(response_type, worker_id, frame.sequence, json_bytes(response)),
                    )
                    if response_type == DONE:
                        break

                elif frame.frame_type == RESULT:
                    result = parse_json(frame.payload)
                    task_id = int(result["task_id"])
                    attempt = int(result["attempt"])
                    supplied_digest = str(result["digest"])
                    with self.lock:
                        record = self.tasks.get(task_id)
                        is_current = (
                            record is not None
                            and record.status == "running"
                            and record.worker_id == worker_id
                            and record.attempts == attempt
                        )
                    accepted = False
                    if is_current and record is not None:
                        if record.spec.get("operation") == "sha256_batch":
                            expected = hash_batch(record.spec)
                            accepted = supplied_digest == expected
                        elif record.spec.get("operation") == "fp4_transform":
                            accepted = self._verify_fp4_result(record.spec, worker_id, task_id, supplied_digest)
                        else:
                            raise ValueError("coordinator cannot verify task operation")
                    completed_all = False
                    with self.lock:
                        worker = self.workers.get(worker_id)
                        record = self.tasks.get(task_id)
                        if (
                            accepted
                            and worker is not None
                            and worker.conn is conn
                            and record is not None
                            and record.status == "running"
                            and record.worker_id == worker_id
                            and record.attempts == attempt
                        ):
                            record.status = "complete"
                            record.result = supplied_digest
                            record.worker_id = None
                            record.deadline = 0.0
                            worker.busy_task = None
                            self.accepted_results += 1
                            history = self.worker_history.get(worker_id)
                            if history is not None:
                                history["tasks_completed"] = int(history["tasks_completed"]) + 1
                            completed_all = all(item.status == "complete" for item in self.tasks.values())
                        # On rejection, retain the lease until disconnect cleanup
                        # requeues it. Never strand a task in the running state.
                    self._send_worker_frame(
                        worker_id, conn,
                        Frame(ACK, worker_id, frame.sequence, json_bytes({
                            "task_id": task_id, "attempt": attempt, "accepted": accepted
                        })),
                    )
                    if not accepted:
                        raise ValueError("task result failed identity or digest verification")
                    if completed_all:
                        # Workers receive DONE on their next TASK_REQUEST,
                        # after their current RESULT has been acknowledged.
                        self.done.set()
                    print("ODC_TASK_COMPLETE", task_id, "WORKER", worker_id, flush=True)

                else:
                    raise ValueError("unexpected ODC frame type: %s" % frame.frame_type)

        except (EOFError, OSError):
            pass
        except Exception as exc:
            with self.lock:
                self.errors.append("worker %s: %r" % (worker_id, exc))
            print("ODC_WORKER_ERROR", worker_id, repr(exc), flush=True)
        finally:
            if worker_id is not None:
                self._drop_worker(worker_id, conn)
            else:
                try:
                    conn.close()
                except OSError:
                    pass

    def _verify_fp4_result(self, task: JSON, worker_id: int, task_id: int, supplied_digest: str) -> bool:
        try:
            source = self.memory.get(str(task["input_key"]))
            count = int(task["node_count"])
            expected_output = bytearray((count + 1) // 2)
            transform_fp4_packed_into(bytearray(source), expected_output, count, worker_id, task_id)
            expected_digest = self.memory.digest(expected_output)
            if supplied_digest != expected_digest:
                return False
            received = self.memory.get(supplied_digest)
            return received == bytes(expected_output)
        except (KeyError, ValueError, TypeError):
            return False

    def _route_service_call(
        self,
        client_id: int,
        client_conn: socket.socket,
        frame: Frame,
    ) -> tuple[int, bytes]:
        request = parse_json(frame.payload)
        service_name = str(request.get("service", ""))
        operation = str(request.get("operation", ""))
        arguments = request.get("arguments", {})
        if not re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", service_name):
            raise ValueError("invalid service name")
        if not re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", operation):
            raise ValueError("invalid service operation")
        if not isinstance(arguments, dict):
            raise ValueError("service arguments must be a JSON object")

        with self.lock:
            providers = [
                provider_id
                for provider_id in self.services.get(service_name, {})
                if provider_id in self.workers
                and "service" in self.workers[provider_id].metadata.get("roles", [])
            ]
            if not providers:
                return SERVICE_MISS, json_bytes({
                    "service": service_name,
                    "operation": operation,
                    "error": "no service provider is currently connected",
                })
            # Prefer the provider with the fewest outstanding calls; worker ID
            # gives a deterministic tie-break while preserving multi-provider use.
            provider_id = min(
                providers,
                key=lambda candidate: (
                    sum(
                        1 for pending in self.pending_service_calls.values()
                        if pending.provider_worker_id == candidate and not pending.event.is_set()
                    ),
                    candidate,
                ),
            )
            request_id = self.next_service_call_id
            self.next_service_call_id += 1
            pending = PendingServiceCall(request_id, provider_id)
            self.pending_service_calls[request_id] = pending
            provider = self.workers[provider_id]

        try:
            routed = self._send_worker_frame(
                provider_id,
                provider.conn,
                Frame(
                    SERVICE_REQUEST,
                    provider_id,
                    request_id & 0xFFFFFFFF,
                    json_bytes({
                        "request_id": request_id,
                        "service": service_name,
                        "operation": operation,
                        "arguments": arguments,
                        "client_id": client_id,
                    }),
                ),
            )
        except OSError:
            routed = False
        if not routed:
            pending.error = "selected service provider disconnected"
            pending.event.set()
        elif not pending.event.wait(self.service_call_timeout):
            pending.error = "service call timed out"

        with self.lock:
            self.pending_service_calls.pop(request_id, None)

        if pending.error:
            return SERVICE_ERROR, json_bytes({
                "request_id": request_id,
                "service": service_name,
                "operation": operation,
                "error": pending.error,
                "provider_worker_id": provider_id,
            })
        return SERVICE_RESULT, json_bytes({
            "request_id": request_id,
            "service": service_name,
            "operation": operation,
            "provider_worker_id": provider_id,
            "result": pending.result,
        })

    def _send_worker_frame(self, worker_id: int, conn: socket.socket, frame: Frame) -> bool:
        with self.lock:
            worker = self.workers.get(worker_id)
            if worker is None or worker.conn is not conn:
                return False
            send_lock = worker.send_lock
        with send_lock:
            send_frame(conn, frame)
        return True

    def _broadcast_done(self) -> None:
        payload = json_bytes({"state": "complete"})
        with self.lock:
            targets = [
                (worker.worker_id, worker.conn, worker.send_lock)
                for worker in self.workers.values()
                if worker.busy_task is None
            ]
        for worker_id, conn, send_lock in targets:
            try:
                with send_lock:
                    send_frame(conn, Frame(DONE, worker_id, 0, payload))
            except OSError:
                self._drop_worker(worker_id, conn)

    def _lease_next(self, worker_id: int) -> tuple[int, JSON]:
        with self.lock:
            worker = self.workers.get(worker_id)
            if worker is None:
                raise ValueError("unregistered worker requested work")
            worker.last_seen = time.monotonic()
            if "compute" not in worker.metadata.get("roles", []):
                raise PermissionError("client-only peers cannot request compute tasks")
            if worker.busy_task is not None:
                raise ValueError("worker requested another task while holding a lease")
            if not self.minimum_workers_ready:
                return HEARTBEAT, {"state": "wait", "reason": "waiting-for-workers"}
            if self.initial_wave_pending and worker_id not in self.initial_wave_pending:
                return HEARTBEAT, {"state": "wait", "reason": "waiting-for-first-task-wave"}
            if self.pending:
                task_id = self.pending[0]
                record = self.tasks[task_id]
                required_capability = str(record.spec.get("operation", ""))
                worker_capabilities = set(worker.metadata.get("capabilities", []))
                if required_capability not in worker_capabilities:
                    self.initial_wave_pending.discard(worker_id)
                    return HEARTBEAT, {
                        "state": "wait",
                        "reason": "worker-missing-capability",
                        "required": required_capability,
                    }
                if required_capability == "fp4_transform" and "logical-memory" not in worker_capabilities:
                    self.initial_wave_pending.discard(worker_id)
                    return HEARTBEAT, {
                        "state": "wait",
                        "reason": "worker-missing-capability",
                        "required": "logical-memory",
                    }
                task_id = self.pending.popleft()
                self.initial_wave_pending.discard(worker_id)
                if record.status != "queued":
                    raise RuntimeError("pending queue contains a non-queued task")
                record.status = "running"
                record.attempts += 1
                record.worker_id = worker_id
                record.deadline = time.monotonic() + self.lease_seconds
                worker.busy_task = task_id
                print(
                    "ODC_TASK_LEASE",
                    task_id,
                    "WORKER",
                    worker_id,
                    "ATTEMPT",
                    record.attempts,
                    flush=True,
                )
                return TASK, {
                    "task": record.spec,
                    "attempt": record.attempts,
                }
            if all(item.status == "complete" for item in self.tasks.values()):
                self.done.set()
                return DONE, {"state": "complete"}
            # There may be fewer tasks than worker slots. Once the queue is
            # empty, allow outstanding work to drain instead of waiting for
            # first-wave assignments that can no longer be made.
            self.initial_wave_pending.clear()
            return HEARTBEAT, {"state": "wait", "reason": "tasks-in-flight"}

    def _drop_worker(self, worker_id: int, conn: socket.socket) -> None:
        with self.lock:
            worker = self.workers.get(worker_id)
            if worker is not None and worker.conn is conn:
                self.workers.pop(worker_id, None)
                self.initial_wave_pending.discard(worker_id)
                for pending in self.pending_service_calls.values():
                    if pending.provider_worker_id == worker_id and not pending.event.is_set():
                        pending.error = "service provider disconnected"
                        pending.event.set()
                for service_name in list(self.services):
                    self.services[service_name].pop(worker_id, None)
                    if not self.services[service_name]:
                        self.services.pop(service_name, None)
                task_id = worker.busy_task
                if task_id is not None:
                    record = self.tasks[task_id]
                    if record.status == "running" and record.worker_id == worker_id:
                        record.status = "queued"
                        record.worker_id = None
                        record.deadline = 0.0
                        self.pending.appendleft(task_id)
                        self.requeued += 1
                        print("ODC_TASK_REQUEUED", task_id, "AFTER_WORKER_LOSS", worker_id, flush=True)
        try:
            conn.close()
        except OSError:
            pass

    def _watchdog_loop(self) -> None:
        while not self.stopping.wait(0.25):
            now = time.monotonic()
            expired: list[tuple[int, socket.socket]] = []
            with self.lock:
                for worker_id, worker in list(self.workers.items()):
                    task_expired = False
                    if worker.busy_task is not None:
                        task_expired = self.tasks[worker.busy_task].deadline < now
                    if now - worker.last_seen > self.heartbeat_timeout or task_expired:
                        expired.append((worker_id, worker.conn))
            for worker_id, conn in expired:
                try:
                    conn.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
                self._drop_worker(worker_id, conn)

    def summary(self) -> JSON:
        with self.lock:
            counts = {
                state: sum(1 for item in self.tasks.values() if item.status == state)
                for state in ("queued", "running", "complete")
            }
            attempts = sum(item.attempts for item in self.tasks.values())
            return {
                "workers_connected": len(self.workers),
                "compute_workers_connected": sum(
                    1 for worker in self.workers.values()
                    if "compute" in worker.metadata.get("roles", [])
                ),
                "services": {
                    name: [dict(provider) for _, provider in sorted(providers.items())]
                    for name, providers in sorted(self.services.items())
                },
                "tasks": len(self.tasks),
                "queued": counts["queued"],
                "running": counts["running"],
                "completed": counts["complete"],
                "attempts": attempts,
                "requeued": self.requeued,
                "verified_results": self.accepted_results,
                "logical_memory": self.memory.stats().__dict__,
                "workers": [dict(value) for _, value in sorted(self.worker_history.items())],
                "node_totals": self._node_totals(),
                "errors": list(self.errors),
            }

    def _node_totals(self) -> list[JSON]:
        totals: dict[str, JSON] = {}
        for value in self.worker_history.values():
            if "compute" not in value.get("roles", []):
                continue
            node_id = str(value["node_id"])
            entry = totals.setdefault(node_id, {
                "node_id": node_id,
                "hostname": value["hostname"],
                "host_cpu_count": value["host_cpu_count"],
                "worker_slots": 0,
                "tasks_completed": 0,
            })
            entry["worker_slots"] = int(entry["worker_slots"]) + 1
            entry["tasks_completed"] = int(entry["tasks_completed"]) + int(value["tasks_completed"])
        return [totals[key] for key in sorted(totals)]

    def stop(self) -> None:
        self.stopping.set()
        if self.listener is not None:
            try:
                self.listener.close()
            except OSError:
                pass
        with self.lock:
            conns = [worker.conn for worker in self.workers.values()]
        for conn in conns:
            try:
                conn.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                conn.close()
            except OSError:
                pass
        if self.accept_thread is not None:
            self.accept_thread.join(timeout=2)
        if self.watchdog_thread is not None:
            self.watchdog_thread.join(timeout=2)


def run_worker(
    host: str,
    port: int,
    worker_id: int,
    heartbeat_interval: float = 1.0,
    auth_token: str | None = None,
    node_id: str | None = None,
    worker_cache_capacity_bytes: int = 64 * 1024 * 1024,
    services: list[str] | None = None,
) -> JSON:
    """Connect outbound, advertise local resources, execute leases and report results."""
    if not 1 <= worker_id <= 65535:
        raise ValueError("worker ID must be in the range 1..65535")
    conn = socket.create_connection((host, port), timeout=20)
    conn.settimeout(None)
    conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    send_lock = threading.Lock()
    state_lock = threading.Lock()
    stop_heartbeat = threading.Event()
    current: dict[str, int] = {}
    heartbeat_sequence = 0
    stats: JSON = {
        "worker_id": worker_id,
        "tasks": 0,
        "work_units": 0,
        "cpu_seconds": 0.0,
    }
    object_cache = WorkerObjectCache(worker_cache_capacity_bytes)

    metadata = {
        "worker_id": worker_id,
        "node_id": node_id or os.environ.get("ODC_NODE_ID") or socket.gethostname(),
        "hostname": socket.gethostname(),
        "cpu_count": 1,
        "host_cpu_count": os.cpu_count() or 1,
        "memory_bytes": memory_bytes(),
        "memory_scope": "host",
        "roles": ["compute"],
        "services": [
            {"name": name, "version": "1", "capabilities": []}
            for name in (services or [])
        ],
        "capabilities": ["sha256_batch", "fp4_transform", "logical-memory"],
        "transport": "matrixflow-framed-tcp",
        "auth_token": auth_token or "",
    }
    send_frame(conn, Frame(HELLO, worker_id, 0, json_bytes(metadata)))

    def heartbeat_sender() -> None:
        nonlocal heartbeat_sequence
        while not stop_heartbeat.wait(heartbeat_interval):
            with state_lock:
                task_id = current.get("task_id")
                attempt = current.get("attempt")
            heartbeat_sequence = (heartbeat_sequence + 1) & 0xFFFFFFFF
            try:
                with send_lock:
                    send_frame(conn, Frame(
                        HEARTBEAT, worker_id, heartbeat_sequence,
                        json_bytes({"task_id": task_id, "attempt": attempt}),
                    ))
            except OSError:
                return

    heartbeat_thread = threading.Thread(target=heartbeat_sender, daemon=True)
    heartbeat_thread.start()
    def memory_get(digest: str, sequence: int) -> bytes:
        try:
            return object_cache.get(digest)
        except KeyError:
            pass
        raw_digest = bytes.fromhex(digest)
        if len(raw_digest) != 32:
            raise ValueError("invalid logical-memory content address")
        with send_lock:
            send_frame(conn, Frame(MEMORY_GET, worker_id, sequence, raw_digest))
        response = recv_frame(conn)
        if response.peer_id != worker_id or response.sequence != sequence:
            raise ValueError("logical-memory response identity mismatch")
        if response.frame_type == MEMORY_MISS:
            raise KeyError(digest)
        if response.frame_type != MEMORY_VALUE:
            raise ValueError("unexpected logical-memory read response")
        if hashlib.sha256(response.payload).hexdigest() != digest:
            raise ValueError("logical-memory object failed client-side SHA-256 check")
        object_cache.put(digest, response.payload)
        return response.payload

    def memory_put(payload: bytes, sequence: int) -> str:
        digest = hashlib.sha256(payload).hexdigest()
        with send_lock:
            send_frame(conn, Frame(MEMORY_PUT, worker_id, sequence, bytes.fromhex(digest) + payload))
        response = recv_frame(conn)
        if (
            response.frame_type != MEMORY_ACK
            or response.peer_id != worker_id
            or response.sequence != sequence
            or response.payload != bytes.fromhex(digest)
        ):
            raise ValueError("logical-memory write was not acknowledged")
        return digest

    request_sequence = 0
    try:
        while True:
            request_sequence = (request_sequence + 1) & 0xFFFFFFFF
            with send_lock:
                send_frame(conn, Frame(TASK_REQUEST, worker_id, request_sequence, b""))
            frame = recv_frame(conn)
            if frame.peer_id != worker_id:
                raise ValueError("coordinator response peer ID mismatch")
            if frame.frame_type == HEARTBEAT:
                wait_message = parse_json(frame.payload)
                if wait_message.get("state") != "wait":
                    raise ValueError("unexpected coordinator heartbeat")
                time.sleep(0.10)
                continue
            if frame.frame_type == DONE:
                break
            if frame.frame_type != TASK:
                raise ValueError("unexpected coordinator frame type: %s" % frame.frame_type)

            message = parse_json(frame.payload)
            task = message["task"]
            attempt = int(message["attempt"])
            task_id = int(task["task_id"])
            with state_lock:
                current.update({"task_id": task_id, "attempt": attempt})
            started = time.process_time()
            operation = task.get("operation")
            if operation == "sha256_batch":
                digest = hash_batch(task)
                work_units = int(task["count"]) * int(task["rounds"])
            elif operation == "fp4_transform":
                source = memory_get(str(task["input_key"]), task_id)
                node_count = int(task["node_count"])
                required = (node_count + 1) // 2
                if len(source) != required:
                    raise ValueError("logical-memory FP4 input has incorrect packed size")
                output = bytearray(required)
                transform_fp4_packed_into(bytearray(source), output, node_count, worker_id, task_id)
                digest = memory_put(bytes(output), task_id)
                work_units = node_count
            else:
                raise ValueError("worker does not support task operation: %s" % operation)
            cpu_seconds = time.process_time() - started
            result = {
                "task_id": task_id,
                "attempt": attempt,
                "digest": digest,
                "work_units": work_units,
                "cpu_seconds": cpu_seconds,
            }
            with send_lock:
                send_frame(conn, Frame(RESULT, worker_id, task_id, json_bytes(result)))
            ack_frame = recv_frame(conn)
            if ack_frame.frame_type != ACK or ack_frame.peer_id != worker_id:
                raise ValueError("missing task acknowledgement")
            ack = parse_json(ack_frame.payload)
            if ack.get("task_id") != task_id or ack.get("attempt") != attempt or not ack.get("accepted"):
                raise ValueError("coordinator rejected task result")
            with state_lock:
                current.clear()
            stats["tasks"] += 1
            stats["work_units"] += result["work_units"]
            stats["cpu_seconds"] += cpu_seconds
    finally:
        stop_heartbeat.set()
        heartbeat_thread.join(timeout=2)
        stats["object_cache"] = object_cache.stats().__dict__
        try:
            conn.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        conn.close()

    return stats


def discover_service(
    host: str,
    port: int,
    client_id: int,
    service_name: str,
    auth_token: str,
) -> JSON:
    """Open a client session and discover providers for one logical service."""
    if not 1 <= client_id <= 65535:
        raise ValueError("client ID must be in the range 1..65535")
    if not re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", service_name):
        raise ValueError("invalid service name")
    conn = socket.create_connection((host, port), timeout=15)
    try:
        metadata = {
            "worker_id": client_id,
            "node_id": "service-discovery-client",
            "hostname": socket.gethostname(),
            "roles": ["client"],
            "services": [],
            "capabilities": [],
            "auth_token": auth_token,
        }
        send_frame(conn, Frame(HELLO, client_id, 0, json_bytes(metadata)))
        send_frame(conn, Frame(
            SERVICE_DISCOVER, client_id, 1,
            json_bytes({"service": service_name}),
        ))
        response = recv_frame(conn)
        if response.peer_id != client_id or response.sequence != 1:
            raise ValueError("service discovery response identity mismatch")
        if response.frame_type not in (SERVICE_LIST, SERVICE_MISS):
            raise ValueError("unexpected service discovery response")
        result = parse_json(response.payload)
        return {
            "service": service_name,
            "available": response.frame_type == SERVICE_LIST,
            "providers": result.get("providers", []),
        }
    finally:
        conn.close()


def call_service(
    host: str,
    port: int,
    client_id: int,
    service_name: str,
    operation: str,
    arguments: JSON,
    auth_token: str,
    timeout: float = 20.0,
) -> JSON:
    """Call a registered service through the coordinator's request router."""
    if not 1 <= client_id <= 65535:
        raise ValueError("client ID must be in the range 1..65535")
    if not re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", service_name):
        raise ValueError("invalid service name")
    if not re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", operation):
        raise ValueError("invalid service operation")
    if not isinstance(arguments, dict):
        raise ValueError("service arguments must be a JSON object")

    conn = socket.create_connection((host, port), timeout=timeout)
    try:
        conn.settimeout(timeout)
        metadata = {
            "worker_id": client_id,
            "node_id": "service-call-client",
            "hostname": socket.gethostname(),
            "roles": ["client"],
            "services": [],
            "capabilities": [],
            "auth_token": auth_token,
        }
        send_frame(conn, Frame(HELLO, client_id, 0, json_bytes(metadata)))
        send_frame(conn, Frame(
            SERVICE_CALL,
            client_id,
            1,
            json_bytes({
                "service": service_name,
                "operation": operation,
                "arguments": arguments,
            }),
        ))
        response = recv_frame(conn)
        if response.peer_id != client_id or response.sequence != 1:
            raise ValueError("service call response identity mismatch")
        result = parse_json(response.payload)
        if response.frame_type == SERVICE_MISS:
            raise LookupError(result.get("error", "no service provider available"))
        if response.frame_type == SERVICE_ERROR:
            raise RuntimeError(result.get("error", "service call failed"))
        if response.frame_type != SERVICE_RESULT:
            raise ValueError("unexpected service call response frame")
        return result
    finally:
        try:
            conn.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        conn.close()


def _execute_service_operation(
    service_name: str,
    operation: str,
    arguments: JSON,
    metadata: JSON,
    store: ContentAddressedMemory | PersistentContentAddressedStore,
) -> JSON:
    if service_name == "matrixflow-object-store":
        if operation == "put":
            data_hex = str(arguments.get("data_hex", ""))
            if len(data_hex) > 12 * 1024 * 1024:
                raise ValueError("object payload exceeds 6 MiB service limit")
            try:
                data = bytes.fromhex(data_hex)
            except ValueError as exc:
                raise ValueError("data_hex is not valid hexadecimal") from exc
            expected = arguments.get("expected_digest")
            digest = store.put(data, expected_digest=str(expected) if expected else None)
            return {"digest": digest, "size": len(data), "stored": True}

        if operation == "get":
            digest = str(arguments.get("digest", ""))
            data = store.get(digest)
            if len(data) > 6 * 1024 * 1024:
                raise ValueError("object exceeds 6 MiB service response limit")
            return {"digest": digest, "size": len(data), "data_hex": data.hex()}

        if operation == "contains":
            digest = str(arguments.get("digest", ""))
            return {"digest": digest, "contains": store.contains(digest)}

        if operation == "delete":
            digest = str(arguments.get("digest", ""))
            return {"digest": digest, "deleted": store.delete(digest)}

        if operation == "stats":
            return store.stats().__dict__

        raise ValueError("unsupported matrixflow-object-store operation")

    if service_name == "odc.node-info":
        if operation not in ("ping", "info"):
            raise ValueError("unsupported odc.node-info operation")
        return {
            "status": "ok",
            "worker_id": int(metadata["worker_id"]),
            "node_id": str(metadata.get("node_id", "")),
            "hostname": str(metadata.get("hostname", "")),
            "cpu_count": int(metadata.get("host_cpu_count", metadata.get("cpu_count", 1)) or 1),
            "memory_bytes": int(metadata.get("memory_bytes", 0) or 0),
        }

    raise ValueError("service is not supported by this provider runtime")


def run_service_provider(
    host: str,
    port: int,
    worker_id: int,
    node_id: str,
    service_names: list[str],
    auth_token: str,
    store_dir: str | None = None,
    capacity_mb: int = 512,
    heartbeat_interval: float = 1.0,
    stop_event: threading.Event | None = None,
) -> JSON:
    """Host a fixed set of ODC services on a dedicated outbound TCP session."""
    if not 1 <= worker_id <= 65535:
        raise ValueError("worker ID must be in the range 1..65535")
    if not service_names:
        raise ValueError("at least one service must be advertised")
    if capacity_mb <= 0:
        raise ValueError("service store capacity must be positive")
    allowed = {"matrixflow-object-store", "odc.node-info"}
    if any(name not in allowed for name in service_names):
        raise ValueError("unsupported service name")
    service_names = sorted(set(service_names))

    capacity_bytes = capacity_mb * 1024 * 1024
    store: ContentAddressedMemory | PersistentContentAddressedStore
    if store_dir:
        store = PersistentContentAddressedStore(store_dir, capacity_bytes)
    else:
        store = ContentAddressedMemory(capacity_bytes)

    service_capabilities = {
        "matrixflow-object-store": ["put", "get", "contains", "delete", "stats"],
        "odc.node-info": ["ping", "info"],
    }
    metadata = {
        "worker_id": worker_id,
        "node_id": node_id,
        "hostname": socket.gethostname(),
        "cpu_count": 0,
        "host_cpu_count": os.cpu_count() or 1,
        "memory_bytes": memory_bytes(),
        "memory_scope": "host",
        "roles": ["service"],
        "capabilities": [],
        "services": [
            {
                "name": name,
                "version": "1",
                "capabilities": service_capabilities[name],
            }
            for name in service_names
        ],
        "transport": "matrixflow-framed-tcp",
        "auth_token": auth_token,
    }

    conn = socket.create_connection((host, port), timeout=20)
    conn.settimeout(None)
    conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    send_lock = threading.Lock()
    stopping = stop_event or threading.Event()
    heartbeat_stop = threading.Event()
    heartbeat_sequence = 0
    call_count = 0
    call_errors = 0

    send_frame(conn, Frame(HELLO, worker_id, 0, json_bytes(metadata)))

    def heartbeat_sender() -> None:
        nonlocal heartbeat_sequence
        while not heartbeat_stop.wait(heartbeat_interval):
            heartbeat_sequence = (heartbeat_sequence + 1) & 0xFFFFFFFF
            try:
                with send_lock:
                    send_frame(conn, Frame(
                        HEARTBEAT,
                        worker_id,
                        heartbeat_sequence,
                        json_bytes({"task_id": None, "attempt": None}),
                    ))
            except OSError:
                return

    heartbeat_thread = threading.Thread(target=heartbeat_sender, daemon=True)
    heartbeat_thread.start()
    try:
        while not stopping.is_set():
            readable, _, _ = select.select([conn], [], [], 0.25)
            if not readable:
                continue
            frame = recv_frame(conn)
            if frame.peer_id != worker_id:
                raise ValueError("service request peer ID mismatch")
            if frame.frame_type != SERVICE_REQUEST:
                raise ValueError("unexpected frame at ODC service provider")
            request = parse_json(frame.payload)
            request_id = int(request["request_id"])
            service_name = str(request["service"])
            operation = str(request["operation"])
            arguments = request.get("arguments", {})
            if service_name not in service_names or not isinstance(arguments, dict):
                raise PermissionError("request is outside the provider's advertised services")
            try:
                result = _execute_service_operation(
                    service_name, operation, arguments, metadata, store
                )
                response = {
                    "request_id": request_id,
                    "result": result,
                    "error": None,
                }
            except Exception as exc:
                call_errors += 1
                response = {
                    "request_id": request_id,
                    "result": None,
                    "error": "%s: %s" % (type(exc).__name__, str(exc)),
                }
            call_count += 1
            with send_lock:
                send_frame(conn, Frame(
                    SERVICE_RESULT,
                    worker_id,
                    frame.sequence,
                    json_bytes(response),
                ))
    except (EOFError, OSError):
        pass
    finally:
        heartbeat_stop.set()
        heartbeat_thread.join(timeout=2)
        try:
            conn.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        conn.close()

    return {
        "worker_id": worker_id,
        "node_id": node_id,
        "services": service_names,
        "calls": call_count,
        "errors": call_errors,
        "store": store.stats().__dict__,
    }


def worker_pool_main(args: argparse.Namespace) -> int:
    """Launch several independent ODC worker sessions to use a node's CPU cores."""
    if args.count < 1 or args.worker_id_base < 1 or args.worker_id_base + args.count - 1 > 65535:
        raise ValueError("worker pool size or worker ID range is invalid")
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(HERE) + os.pathsep + environment.get("PYTHONPATH", "")
    node_id = getattr(args, "node_id", None) or "node-%d" % args.worker_id_base
    children: list[tuple[int, subprocess.Popen]] = []
    script = str(Path(__file__).resolve())
    for slot in range(args.count):
        worker_id = args.worker_id_base + slot
        command = [
            sys.executable, script, "worker",
            "--host", args.host,
            "--port", str(args.port),
            "--worker-id", str(worker_id),
            "--node-id", node_id,
            "--heartbeat-interval", str(args.heartbeat_interval),
            "--cache-capacity-mb", str(getattr(args, "cache_capacity_mb", 64)),
            "--auth-token", args.auth_token,
        ]
        for service_name in getattr(args, "service", []):
            command.extend(["--service", service_name])
        child = subprocess.Popen(command, cwd=str(HERE.parents[1]), env=environment)
        children.append((worker_id, child))
        print("ODC_WORKER_POOL_SLOT_START", worker_id, flush=True)

    failed: list[tuple[int, int]] = []
    for worker_id, child in children:
        return_code = child.wait()
        print("ODC_WORKER_POOL_SLOT_EXIT", worker_id, return_code, flush=True)
        if return_code != 0:
            failed.append((worker_id, return_code))
    print("ODC_WORKER_POOL_SUMMARY", json.dumps({
        "slots": len(children),
        "failed": failed,
    }, sort_keys=True), flush=True)
    return 1 if failed else 0


def coordinator_main(args: argparse.Namespace) -> int:
    memory_capacity = args.memory_capacity_mb * 1024 * 1024
    logical_memory = (
        PersistentContentAddressedStore(args.memory_dir, memory_capacity)
        if args.memory_dir
        else ContentAddressedMemory(memory_capacity)
    )
    tasks = (
        make_fp4_tasks(
            logical_memory,
            args.tasks,
            args.fp4_nodes,
            shared_input=args.share_fp4_input,
        )
        if args.operation == "fp4_transform"
        else make_demo_tasks(args.tasks, args.count, args.rounds)
    )
    server = ODCServer(
        host=args.host,
        port=args.port,
        tasks=tasks,
        memory_store=logical_memory,
        required_workers=args.required_workers,
        heartbeat_timeout=args.heartbeat_timeout,
        lease_seconds=args.lease_seconds,
        auth_token=args.auth_token,
    )
    host, port = server.start()
    print("ODC_COORDINATOR_READY", host, port, "REQUIRED_WORKERS", args.required_workers, flush=True)
    try:
        if not server.done.wait(args.timeout):
            print("ODC_TIMEOUT", server.summary(), flush=True)
            return 1
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            # Allow workers to receive their final DONE frame and close cleanly.
            with server.lock:
                if not server.workers:
                    break
            time.sleep(0.1)
        summary = server.summary()
        print("ODC_SUMMARY", json.dumps(summary, sort_keys=True), flush=True)
        passed = (
            summary["completed"] == args.tasks
            and summary["queued"] == 0
            and summary["running"] == 0
            and summary["verified_results"] == args.tasks
            and summary["errors"] == []
        )
        if passed:
            print("ODC_RUN_PASS", flush=True)
            return 0
        return 1
    finally:
        server.stop()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Open Distributed Computer prototype")
    sub = parser.add_subparsers(dest="mode", required=True)
    coordinator = sub.add_parser("coordinator")
    coordinator.add_argument("--host", default="0.0.0.0")
    coordinator.add_argument("--port", type=int, default=8771)
    coordinator.add_argument("--tasks", type=int, default=48)
    coordinator.add_argument("--count", type=int, default=32)
    coordinator.add_argument("--rounds", type=int, default=512)
    coordinator.add_argument("--operation", choices=("sha256_batch", "fp4_transform"), default="sha256_batch")
    coordinator.add_argument("--fp4-nodes", type=int, default=65536)
    coordinator.add_argument("--share-fp4-input", action="store_true")
    coordinator.add_argument("--memory-capacity-mb", type=int, default=128)
    coordinator.add_argument("--memory-dir", default=os.environ.get("ODC_MEMORY_DIR"))
    coordinator.add_argument("--required-workers", type=int, default=3)
    coordinator.add_argument("--heartbeat-timeout", type=float, default=12.0)
    coordinator.add_argument("--lease-seconds", type=float, default=20.0)
    coordinator.add_argument("--timeout", type=float, default=600.0)
    coordinator.add_argument("--auth-token", default=os.environ.get("ODC_AUTH_TOKEN"))
    discover = sub.add_parser("discover")
    discover.add_argument("--host", required=True)
    discover.add_argument("--port", type=int, required=True)
    discover.add_argument("--client-id", type=int, required=True)
    discover.add_argument("--service-name", required=True)
    discover.add_argument("--auth-token", default=os.environ.get("ODC_AUTH_TOKEN"))
    call = sub.add_parser("call")
    call.add_argument("--host", required=True)
    call.add_argument("--port", type=int, required=True)
    call.add_argument("--client-id", type=int, required=True)
    call.add_argument("--service-name", required=True)
    call.add_argument("--operation", required=True)
    call.add_argument("--arguments-json", default="{}")
    call.add_argument("--timeout", type=float, default=20.0)
    call.add_argument("--auth-token", default=os.environ.get("ODC_AUTH_TOKEN"))
    service_worker = sub.add_parser("service-worker")
    service_worker.add_argument("--host", required=True)
    service_worker.add_argument("--port", type=int, required=True)
    service_worker.add_argument("--worker-id", type=int, required=True)
    service_worker.add_argument("--node-id", default=os.environ.get("ODC_NODE_ID", "odc-service-node"))
    service_worker.add_argument("--service", action="append", required=True)
    service_worker.add_argument("--store-dir", default=os.environ.get("ODC_SERVICE_STORE_DIR"))
    service_worker.add_argument("--capacity-mb", type=int, default=512)
    service_worker.add_argument("--heartbeat-interval", type=float, default=1.0)
    service_worker.add_argument("--auth-token", default=os.environ.get("ODC_AUTH_TOKEN"))
    worker = sub.add_parser("worker")
    worker.add_argument("--host", required=True)
    worker.add_argument("--port", type=int, required=True)
    worker.add_argument("--worker-id", type=int, required=True)
    worker.add_argument("--node-id", default=os.environ.get("ODC_NODE_ID"))
    worker.add_argument("--heartbeat-interval", type=float, default=1.0)
    worker.add_argument("--cache-capacity-mb", type=int, default=64)
    worker.add_argument("--service", action="append", default=[])
    worker.add_argument("--auth-token", default=os.environ.get("ODC_AUTH_TOKEN"))
    pool = sub.add_parser("worker-pool")
    pool.add_argument("--host", required=True)
    pool.add_argument("--port", type=int, required=True)
    pool.add_argument("--worker-id-base", type=int, required=True)
    pool.add_argument("--node-id", default=os.environ.get("ODC_NODE_ID"))
    pool.add_argument("--count", type=int, default=4)
    pool.add_argument("--heartbeat-interval", type=float, default=1.0)
    pool.add_argument("--cache-capacity-mb", type=int, default=64)
    pool.add_argument("--service", action="append", default=[])
    pool.add_argument("--auth-token", default=os.environ.get("ODC_AUTH_TOKEN"))
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if not args.auth_token:
        print("ODC_ERROR: --auth-token or ODC_AUTH_TOKEN is required", flush=True)
        return 2
    if args.mode == "coordinator":
        return coordinator_main(args)
    if args.mode == "discover":
        result = discover_service(
            args.host, args.port, args.client_id, args.service_name, args.auth_token
        )
        print("ODC_SERVICE_DISCOVERY", json.dumps(result, sort_keys=True), flush=True)
        return 0 if result["available"] else 1
    if args.mode == "call":
        try:
            arguments = json.loads(args.arguments_json)
        except json.JSONDecodeError as exc:
            raise ValueError("--arguments-json must contain valid JSON") from exc
        if not isinstance(arguments, dict):
            raise ValueError("--arguments-json must decode to a JSON object")
        result = call_service(
            args.host, args.port, args.client_id, args.service_name,
            args.operation, arguments, args.auth_token, args.timeout,
        )
        print("ODC_SERVICE_RESULT", json.dumps(result, sort_keys=True), flush=True)
        return 0
    if args.mode == "service-worker":
        result = run_service_provider(
            args.host, args.port, args.worker_id, args.node_id,
            args.service, args.auth_token, args.store_dir, args.capacity_mb,
            args.heartbeat_interval,
        )
        print("ODC_SERVICE_WORKER_SUMMARY", json.dumps(result, sort_keys=True), flush=True)
        return 0
    if args.mode == "worker-pool":
        return worker_pool_main(args)
    stats = run_worker(
        args.host, args.port, args.worker_id, args.heartbeat_interval,
        args.auth_token, args.node_id, args.cache_capacity_mb * 1024 * 1024,
        args.service,
    )
    print("ODC_WORKER_SUMMARY", json.dumps(stats, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

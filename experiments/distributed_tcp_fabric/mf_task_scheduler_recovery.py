"""MatrixFlow framed task-queue recovery experiment.

Four outbound TCP workers share a broker-managed FP4 task queue. Worker 2
deliberately stops responding while holding task 0 but leaves its TCP socket
open. The coordinator's lease watchdog expires the task, quarantines the worker,
requeues the unfinished task, and another worker completes it.
"""
from __future__ import annotations

import argparse
import hashlib
import socket
import struct
import threading
import time
import traceback
from collections import defaultdict, deque

from mf_tcp_protocol import (
    ACK, DONE, HEARTBEAT, HELLO, RESULT, TASK, Frame,
    recv_frame, send_frame, pack_fp4, unpack_fp4,
)

WORKERS = 4
TASK_COUNT = 32
NODES = 2048
FAULT_WORKER = 2
FAULT_TASK = 0
LEASE_SECONDS = 5.0
FAULT_STALL_SECONDS = 8.0


def task_values(task_id: int) -> list[int]:
    return [(i * 17 + task_id * 13 + 7) & 15 for i in range(NODES)]


def compute_task(values: list[int], task_id: int) -> list[int]:
    return [(v * v + 3 * v + task_id) & 15 for v in values]


class MatrixFlowTaskScheduler:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.connections: dict[int, socket.socket] = {}
        self.send_locks: dict[int, threading.Lock] = {}
        self.ready: set[int] = set()
        self.done: set[int] = set()
        self.lost: set[int] = set()
        self.queue = deque(range(1, TASK_COUNT))
        self.active: dict[int, int] = {}
        self.lease_deadlines: dict[int, float] = {}
        self.pending: dict[int, int] = {}
        self.completed: set[int] = set()
        self.attempts: dict[int, int] = defaultdict(int)
        self.task_history: dict[int, list[int]] = defaultdict(list)
        self.fault_task_assigned = False
        self.reassigned = 0
        self.lease_expiries = 0
        self.heartbeats = 0
        self.results = 0
        self.errors: list[str] = []
        self.ready_event = threading.Event()
        self.finish_event = threading.Event()

    def send_to(self, worker_id: int, frame: Frame) -> None:
        with self.lock:
            conn = self.connections.get(worker_id)
            send_lock = self.send_locks.get(worker_id)
        if conn is None or send_lock is None:
            raise ConnectionError(f"worker {worker_id} is not connected")
        with send_lock:
            send_frame(conn, frame)

    def handle(self, conn: socket.socket) -> None:
        worker_id = None
        clean_done = False
        try:
            conn.settimeout(180)
            hello = recv_frame(conn)
            if hello.frame_type != HELLO or len(hello.payload) != 1:
                raise ValueError("invalid HELLO")
            worker_id = hello.payload[0]
            if hello.peer_id != worker_id or not 1 <= worker_id <= WORKERS:
                raise ValueError("invalid worker identity")
            with self.lock:
                if worker_id in self.connections or worker_id in self.lost:
                    raise ValueError(f"duplicate worker {worker_id}")
                self.connections[worker_id] = conn
                self.send_locks[worker_id] = threading.Lock()
                self.ready.add(worker_id)
                print("MF_SCHEDULER_CONNECTED", worker_id, flush=True)
                if len(self.ready) == WORKERS:
                    self.ready_event.set()

            while True:
                frame = recv_frame(conn)
                if frame.peer_id != worker_id:
                    raise ValueError("frame peer ID does not match connection")

                if frame.frame_type == HEARTBEAT:
                    if frame.payload != b"REQUEST":
                        raise ValueError("invalid heartbeat/request payload")
                    task_id = None
                    response = None
                    with self.lock:
                        self.heartbeats += 1
                        # Reserve task 0 for worker 2 so the failure injection
                        # is deterministic even if the other workers start first.
                        if worker_id == FAULT_WORKER and not self.fault_task_assigned:
                            task_id = FAULT_TASK
                            self.fault_task_assigned = True
                        elif self.queue:
                            task_id = self.queue.popleft()

                        if task_id is not None:
                            if worker_id in self.active:
                                raise ValueError("worker requested work while holding a lease")
                            self.active[worker_id] = task_id
                            self.lease_deadlines[task_id] = time.monotonic() + LEASE_SECONDS
                            self.pending[task_id] = worker_id
                            self.attempts[task_id] += 1
                            self.task_history[task_id].append(worker_id)
                            if self.attempts[task_id] > 1:
                                self.reassigned += 1
                            response = Frame(
                                TASK,
                                worker_id,
                                task_id,
                                struct.pack("!II", task_id, NODES) + pack_fp4(task_values(task_id)),
                            )
                            print(
                                "MF_SCHEDULER_ASSIGN",
                                "WORKER", worker_id,
                                "TASK", task_id,
                                "ATTEMPT", self.attempts[task_id],
                                flush=True,
                            )
                        elif len(self.completed) == TASK_COUNT and not self.pending:
                            response = Frame(DONE, worker_id, frame.sequence, b"complete")
                        else:
                            response = Frame(ACK, worker_id, frame.sequence, b"WAIT")
                    self.send_to(worker_id, response)

                elif frame.frame_type == RESULT:
                    if len(frame.payload) < 8:
                        raise ValueError("short RESULT payload")
                    task_id, count = struct.unpack("!II", frame.payload[:8])
                    actual = unpack_fp4(frame.payload[8:], count)
                    if task_id != frame.sequence or count != NODES:
                        raise ValueError("result task ID or node count mismatch")
                    expected = compute_task(task_values(task_id), task_id)
                    if actual != expected:
                        raise ValueError(f"incorrect FP4 result for task {task_id}")
                    packed_result = frame.payload[8:]
                    with self.lock:
                        if self.active.get(worker_id) != task_id:
                            raise ValueError("worker returned a task it did not own")
                        if self.pending.get(task_id) != worker_id:
                            raise ValueError("task lease owner mismatch")
                        if task_id in self.completed:
                            raise ValueError("duplicate task result")
                        self.active.pop(worker_id, None)
                        self.lease_deadlines.pop(task_id, None)
                        self.pending.pop(task_id, None)
                        self.completed.add(task_id)
                        self.results += 1
                        completed_count = len(self.completed)
                    digest = hashlib.sha256(packed_result).digest()
                    self.send_to(
                        worker_id,
                        Frame(ACK, worker_id, task_id, struct.pack("!I", task_id) + digest),
                    )
                    print(
                        "MF_SCHEDULER_RESULT_OK",
                        "WORKER", worker_id,
                        "TASK", task_id,
                        "COMPLETED", completed_count,
                        flush=True,
                    )

                elif frame.frame_type == DONE:
                    if frame.payload != b"done":
                        raise ValueError("invalid worker DONE")
                    with self.lock:
                        if worker_id in self.active:
                            raise ValueError("worker ended while holding a task")
                        self.done.add(worker_id)
                        clean_done = True
                        print("MF_SCHEDULER_WORKER_DONE", worker_id, flush=True)
                        if len(self.done) == WORKERS - 1 and len(self.lost) == 1:
                            self.finish_event.set()
                    return

                else:
                    raise ValueError(f"unexpected frame type {frame.frame_type}")

        except Exception as exc:
            detail = f"worker={worker_id} {type(exc).__name__}: {exc}"
            expected_loss = False
            if worker_id is not None:
                with self.lock:
                    leased = self.active.pop(worker_id, None)
                    if worker_id in self.lost:
                        # The watchdog already requeued this worker's task.
                        expected_loss = True
                    elif (
                        worker_id == FAULT_WORKER
                        and leased == FAULT_TASK
                        and not clean_done
                    ):
                        self.pending.pop(leased, None)
                        self.lease_deadlines.pop(leased, None)
                        self.queue.appendleft(leased)
                        self.lost.add(worker_id)
                        expected_loss = True
                        print(
                            "MF_SCHEDULER_WORKER_LOST",
                            worker_id,
                            "TASK", leased,
                            "REQUEUED",
                            flush=True,
                        )
                    elif not clean_done and not self.finish_event.is_set():
                        self.errors.append(detail)
            if not expected_loss and not clean_done and not self.finish_event.is_set():
                print("MF_SCHEDULER_ERROR", detail, flush=True)
                traceback.print_exc()
        finally:
            if worker_id is not None:
                with self.lock:
                    self.connections.pop(worker_id, None)
                    self.send_locks.pop(worker_id, None)
            try:
                conn.close()
            except OSError:
                pass

    def lease_watchdog(self) -> None:
        """Expire workers that do not renew task leases before their deadline."""
        while not self.finish_event.is_set():
            expired = []
            now = time.monotonic()
            with self.lock:
                for worker_id, task_id in list(self.active.items()):
                    deadline = self.lease_deadlines.get(task_id)
                    if deadline is not None and now >= deadline:
                        self.active.pop(worker_id, None)
                        self.lease_deadlines.pop(task_id, None)
                        self.pending.pop(task_id, None)
                        self.queue.appendleft(task_id)
                        self.lost.add(worker_id)
                        self.lease_expiries += 1
                        conn = self.connections.get(worker_id)
                        if conn is not None:
                            expired.append((worker_id, task_id, conn))
                        print(
                            "MF_SCHEDULER_LEASE_EXPIRED",
                            "WORKER", worker_id,
                            "TASK", task_id,
                            "LEASE_SECONDS", LEASE_SECONDS,
                            "REQUEUED",
                            flush=True,
                        )
            for worker_id, task_id, conn in expired:
                try:
                    conn.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
            time.sleep(0.05)

    def run(self) -> None:
        server = socket.socket()
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind(("127.0.0.1", 8765))
        server.listen(WORKERS)
        server.settimeout(180)
        print("MF_SCHEDULER_COORDINATOR_READY", flush=True)

        threads = []
        for _ in range(WORKERS):
            conn, _ = server.accept()
            thread = threading.Thread(target=self.handle, args=(conn,), daemon=True)
            thread.start()
            threads.append(thread)

        if not self.ready_event.wait(180):
            server.close()
            raise SystemExit("worker registration timeout")

        watchdog_thread = threading.Thread(target=self.lease_watchdog, daemon=True)
        watchdog_thread.start()

        for worker_id in range(1, WORKERS + 1):
            self.send_to(worker_id, Frame(ACK, 0, 0, b"READY"))

        if not self.finish_event.wait(240):
            server.close()
            raise SystemExit("scheduler recovery completion timeout")

        with self.lock:
            connected = len(self.ready)
            done = set(self.done)
            lost = set(self.lost)
            completed = set(self.completed)
            pending = dict(self.pending)
            attempts = dict(self.attempts)
            history = {task: list(owners) for task, owners in self.task_history.items()}
            reassigned = self.reassigned
            lease_expiries = self.lease_expiries
            heartbeats = self.heartbeats
            results = self.results
            errors = list(self.errors)
            queue_left = list(self.queue)

        for thread in threads:
            thread.join(timeout=5)
        server.close()

        task0_history = history.get(FAULT_TASK, [])
        print(
            "MF_SCHEDULER_SUMMARY",
            "CONNECTED", connected,
            "DONE", len(done),
            "LOST", len(lost),
            "TASKS", len(completed),
            "RESULTS", results,
            "FP4_NODES", len(completed) * NODES,
            "REASSIGNED", reassigned,
            "LEASE_EXPIRED", lease_expiries,
            "TASK0_ATTEMPTS", attempts.get(FAULT_TASK, 0),
            "TASK0_HISTORY", task0_history,
            "HEARTBEATS", heartbeats,
            "PENDING", len(pending),
            "QUEUED", len(queue_left),
            "ERRORS", len(errors),
            flush=True,
        )
        for error in errors:
            print("MF_SCHEDULER_ERROR_DETAIL", error, flush=True)

        if (
            connected != WORKERS
            or done != {1, 3, 4}
            or lost != {FAULT_WORKER}
            or completed != set(range(TASK_COUNT))
            or results != TASK_COUNT
            or reassigned != 1
            or lease_expiries != 1
            or attempts.get(FAULT_TASK) != 2
            or len(task0_history) != 2
            or task0_history[0] != FAULT_WORKER
            or task0_history[1] == FAULT_WORKER
            or pending
            or queue_left
            or errors
        ):
            raise SystemExit(1)

        print("MF_SCHEDULER_AUTOMATIC_REASSIGNMENT_PASS", flush=True)


def run_worker(worker_id: int, host: str, port: int) -> None:
    if not 1 <= worker_id <= WORKERS:
        raise ValueError("worker ID out of range")
    sock = socket.create_connection((host, port), timeout=90)
    sock.settimeout(180)
    send_frame(sock, Frame(HELLO, worker_id, 0, bytes([worker_id])))
    ready = recv_frame(sock)
    if ready.frame_type != ACK or ready.payload != b"READY":
        raise RuntimeError("coordinator READY handshake failed")

    request_sequence = 0
    completed = 0
    started = time.perf_counter()
    while True:
        send_frame(sock, Frame(HEARTBEAT, worker_id, request_sequence, b"REQUEST"))
        response = recv_frame(sock)
        if response.frame_type == ACK and response.payload == b"WAIT":
            request_sequence += 1
            time.sleep(0.05)
            continue

        if response.frame_type == DONE:
            if response.payload != b"complete":
                raise RuntimeError("invalid coordinator DONE")
            send_frame(sock, Frame(DONE, worker_id, response.sequence, b"done"))
            break

        if response.frame_type != TASK or response.peer_id != worker_id:
            raise RuntimeError(f"unexpected scheduler response {response.frame_type}")
        if len(response.payload) < 8:
            raise RuntimeError("short task payload")
        task_id, count = struct.unpack("!II", response.payload[:8])
        if task_id != response.sequence or count != NODES:
            raise RuntimeError("task metadata mismatch")

        # Deliberate fault injection: worker 2 drops task 0 before computing or
        # returning a result. The broker must detect EOF and requeue its lease.
        if worker_id == FAULT_WORKER and task_id == FAULT_TASK:
            # Leave TCP open but stop sending messages so the broker must
            # expire the lease without relying on EOF detection.
            print(
                "MF_SCHEDULER_INJECTED_SILENT_WORKER",
                "WORKER", worker_id,
                "TASK", task_id,
                "STALL_SECONDS", FAULT_STALL_SECONDS,
                flush=True,
            )
            time.sleep(FAULT_STALL_SECONDS)
            sock.close()
            return

        values = unpack_fp4(response.payload[8:], count)
        expected_input = task_values(task_id)
        if values != expected_input:
            raise RuntimeError("task input data mismatch")
        result = pack_fp4(compute_task(values, task_id))
        send_frame(
            sock,
            Frame(RESULT, worker_id, task_id, struct.pack("!II", task_id, count) + result),
        )
        ack = recv_frame(sock)
        expected_ack = struct.pack("!I", task_id) + hashlib.sha256(result).digest()
        if (
            ack.frame_type != ACK
            or ack.peer_id != worker_id
            or ack.sequence != task_id
            or ack.payload != expected_ack
        ):
            raise RuntimeError(f"ACK verification failed for task {task_id}")
        completed += 1
        request_sequence += 1

    elapsed = time.perf_counter() - started
    print(
        "MF_SCHEDULER_WORKER_SUMMARY",
        "WORKER", worker_id,
        "COMPLETED", completed,
        "SECONDS", round(elapsed, 3),
        flush=True,
    )
    print("MF_SCHEDULER_WORKER_PASS", worker_id, flush=True)
    sock.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("coordinator", "worker"))
    parser.add_argument("--id", type=int, default=0)
    parser.add_argument("--host", default="")
    parser.add_argument("--port", type=int, default=0)
    args = parser.parse_args()

    if args.mode == "coordinator":
        MatrixFlowTaskScheduler().run()
    else:
        if not args.host or not args.port:
            parser.error("worker mode requires --host and --port")
        run_worker(args.id, args.host, args.port)


if __name__ == "__main__":
    main()

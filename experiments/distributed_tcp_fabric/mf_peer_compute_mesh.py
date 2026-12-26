"""MatrixFlow framed peer-originated FP4 task/result mesh experiment.

Each worker opens one outbound TCP connection to a small broker. Any worker
can send FP4 work to any other worker; the target computes the result and the
broker returns that result to the origin. This is logical peer-to-peer routing
through a hub, not direct peer sockets.
"""
from __future__ import annotations

import argparse
import socket
import struct
import threading
import time
import traceback

from mf_tcp_protocol import (
    ACK, DONE, HELLO, PEER_ACK, PEER_DATA, Frame,
    recv_frame, send_frame, pack_fp4, unpack_fp4,
)

WORKERS = 4
ROUNDS = 4
NODES = 4096
TASKS_PER_WORKER = (WORKERS - 1) * ROUNDS
EXPECTED_TOTAL = WORKERS * TASKS_PER_WORKER


def input_values(origin: int, target: int, sequence: int) -> list[int]:
    return [
        (i * 13 + origin * 3 + target * 5 + sequence * 7) & 15
        for i in range(NODES)
    ]


def compute_values(values: list[int], target: int, origin: int, sequence: int) -> list[int]:
    return [
        (value * value + 3 * value + target + origin + sequence) & 15
        for value in values
    ]


class FramedPeerBroker:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.connections: dict[int, socket.socket] = {}
        self.send_locks: dict[int, threading.Lock] = {}
        self.ready = set()
        self.done = set()
        self.pending: dict[tuple[int, int, int], list[int]] = {}
        self.errors: list[str] = []
        self.total_tasks = 0
        self.total_results = 0
        self.total_nodes = 0
        self.ready_event = threading.Event()
        self.done_event = threading.Event()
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
        try:
            conn.settimeout(180)
            hello = recv_frame(conn)
            if hello.frame_type != HELLO or len(hello.payload) != 1:
                raise ValueError("invalid HELLO frame")
            worker_id = hello.payload[0]
            if hello.peer_id != worker_id or not 1 <= worker_id <= WORKERS:
                raise ValueError("invalid HELLO peer ID")
            with self.lock:
                if worker_id in self.connections:
                    raise ValueError(f"duplicate worker {worker_id}")
                self.connections[worker_id] = conn
                self.send_locks[worker_id] = threading.Lock()
                self.ready.add(worker_id)
                print("MF_PEER_CONNECTED", worker_id, flush=True)
                if len(self.ready) == WORKERS:
                    self.ready_event.set()

            while True:
                frame = recv_frame(conn)
                if frame.peer_id != worker_id:
                    raise ValueError("frame peer ID does not match connection")

                if frame.frame_type == PEER_DATA:
                    if len(frame.payload) < 5:
                        raise ValueError("short PEER_DATA payload")
                    target_id, count = struct.unpack("!BI", frame.payload[:5])
                    packed = frame.payload[5:]
                    if target_id == worker_id or not 1 <= target_id <= WORKERS:
                        raise ValueError("invalid PEER_DATA destination")
                    if count != NODES:
                        raise ValueError("unexpected FP4 node count")
                    values = unpack_fp4(packed, count)
                    expected_input = input_values(worker_id, target_id, frame.sequence)
                    if values != expected_input:
                        raise ValueError("peer input payload mismatch")
                    key = (worker_id, target_id, frame.sequence)
                    expected_result = compute_values(values, target_id, worker_id, frame.sequence)
                    with self.lock:
                        if key in self.pending:
                            raise ValueError("duplicate peer task")
                        self.pending[key] = expected_result
                        self.total_tasks += 1
                        self.total_nodes += count
                    routed = Frame(
                        PEER_DATA, worker_id, frame.sequence,
                        struct.pack("!I", count) + packed,
                    )
                    self.send_to(target_id, routed)
                    print("MF_PEER_TASK_ROUTED", worker_id, target_id, frame.sequence, flush=True)

                elif frame.frame_type == PEER_ACK:
                    if len(frame.payload) < 5:
                        raise ValueError("short PEER_ACK payload")
                    origin_id, count = struct.unpack("!BI", frame.payload[:5])
                    packed = frame.payload[5:]
                    if origin_id == worker_id or not 1 <= origin_id <= WORKERS:
                        raise ValueError("invalid PEER_ACK destination")
                    if count != NODES:
                        raise ValueError("unexpected result node count")
                    actual = unpack_fp4(packed, count)
                    key = (origin_id, worker_id, frame.sequence)
                    with self.lock:
                        expected = self.pending.pop(key, None)
                        if expected is None:
                            raise ValueError("unexpected or duplicate peer result")
                        if actual != expected:
                            raise ValueError("coordinator result verification failed")
                        self.total_results += 1
                    routed = Frame(
                        PEER_ACK, worker_id, frame.sequence,
                        struct.pack("!I", count) + packed,
                    )
                    self.send_to(origin_id, routed)
                    print("MF_PEER_RESULT_ROUTED", worker_id, origin_id, frame.sequence, flush=True)

                elif frame.frame_type == DONE:
                    if frame.payload != b"complete":
                        raise ValueError("invalid DONE payload")
                    with self.lock:
                        if worker_id in self.done:
                            raise ValueError("duplicate DONE")
                        self.done.add(worker_id)
                        print("MF_PEER_WORKER_DONE", worker_id, flush=True)
                        if len(self.done) == WORKERS:
                            self.done_event.set()
                    if not self.finish_event.wait(180):
                        raise TimeoutError("coordinator did not finish run")
                    return
                else:
                    raise ValueError(f"unexpected frame type {frame.frame_type}")

        except Exception as exc:
            if not self.finish_event.is_set():
                detail = f"worker={worker_id} {type(exc).__name__}: {exc}"
                with self.lock:
                    self.errors.append(detail)
                print("MF_PEER_ERROR", detail, flush=True)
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

    def run(self) -> None:
        server = socket.socket()
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind(("127.0.0.1", 8765))
        server.listen(WORKERS)
        server.settimeout(180)
        print("MF_PEER_COORDINATOR_READY", flush=True)

        threads = []
        for _ in range(WORKERS):
            conn, _ = server.accept()
            thread = threading.Thread(target=self.handle, args=(conn,), daemon=True)
            thread.start()
            threads.append(thread)

        if not self.ready_event.wait(180):
            server.close()
            raise SystemExit("worker registration timeout")

        for worker_id in range(1, WORKERS + 1):
            self.send_to(worker_id, Frame(ACK, 0, 0, b"READY"))

        if not self.done_event.wait(180):
            server.close()
            raise SystemExit("worker completion timeout")

        with self.lock:
            connected = len(self.ready)
            completed = len(self.done)
            tasks = self.total_tasks
            results = self.total_results
            nodes = self.total_nodes
            pending = len(self.pending)
            errors = len(self.errors)

        for worker_id in range(1, WORKERS + 1):
            try:
                self.send_to(worker_id, Frame(ACK, 0, 1, b"ALL_DONE"))
            except Exception as exc:
                with self.lock:
                    self.errors.append(f"finish ACK to {worker_id}: {exc}")
        self.finish_event.set()

        for thread in threads:
            thread.join(timeout=5)
        server.close()

        with self.lock:
            errors = len(self.errors)
            error_details = list(self.errors)

        print(
            "MF_FRAMED_PEER_SUMMARY",
            "CONNECTED", connected,
            "DONE", completed,
            "TASKS", tasks,
            "RESULTS", results,
            "FP4_NODES", nodes,
            "PENDING", pending,
            "ERRORS", errors,
            flush=True,
        )
        for detail in error_details:
            print("MF_FRAMED_PEER_ERROR_DETAIL", detail, flush=True)

        if (
            connected != WORKERS
            or completed != WORKERS
            or tasks != EXPECTED_TOTAL
            or results != EXPECTED_TOTAL
            or nodes != EXPECTED_TOTAL * NODES
            or pending != 0
            or errors != 0
        ):
            raise SystemExit(1)

        print("MF_FRAMED_PEER_COMPUTE_MESH_PASS", flush=True)


class FramedPeerWorker:
    def __init__(self, worker_id: int, host: str, port: int) -> None:
        self.worker_id = worker_id
        self.host = host
        self.port = port
        self.send_lock = threading.Lock()
        self.condition = threading.Condition()
        self.expected: dict[tuple[int, int], list[int]] = {}
        self.acknowledged: set[tuple[int, int]] = set()
        self.inbound_tasks = 0
        self.errors: list[str] = []
        self.ready_event = threading.Event()
        self.all_done_event = threading.Event()
        self.stop_event = threading.Event()
        self.started = time.perf_counter()
        self.sock: socket.socket | None = None

    def safe_send(self, frame: Frame) -> None:
        if self.sock is None:
            raise ConnectionError("worker socket is not connected")
        with self.send_lock:
            send_frame(self.sock, frame)

    def reader(self) -> None:
        assert self.sock is not None
        try:
            while not self.stop_event.is_set():
                frame = recv_frame(self.sock)
                if frame.frame_type == ACK:
                    if frame.payload == b"READY":
                        self.ready_event.set()
                    elif frame.payload == b"ALL_DONE":
                        self.all_done_event.set()
                        return
                    else:
                        raise ValueError("unknown coordinator ACK")
                elif frame.frame_type == PEER_DATA:
                    origin_id = frame.peer_id
                    if origin_id == self.worker_id or not 1 <= origin_id <= WORKERS:
                        raise ValueError("invalid peer task origin")
                    if len(frame.payload) < 4:
                        raise ValueError("short routed PEER_DATA")
                    count = struct.unpack("!I", frame.payload[:4])[0]
                    values = unpack_fp4(frame.payload[4:], count)
                    expected_input = input_values(origin_id, self.worker_id, frame.sequence)
                    if count != NODES or values != expected_input:
                        raise ValueError("received peer task data mismatch")
                    result = compute_values(values, self.worker_id, origin_id, frame.sequence)
                    response = (
                        struct.pack("!BI", origin_id, count) + pack_fp4(result)
                    )
                    self.safe_send(Frame(PEER_ACK, self.worker_id, frame.sequence, response))
                    with self.condition:
                        self.inbound_tasks += 1
                        self.condition.notify_all()
                elif frame.frame_type == PEER_ACK:
                    target_id = frame.peer_id
                    if target_id == self.worker_id or not 1 <= target_id <= WORKERS:
                        raise ValueError("invalid peer result source")
                    if len(frame.payload) < 4:
                        raise ValueError("short routed PEER_ACK")
                    count = struct.unpack("!I", frame.payload[:4])[0]
                    actual = unpack_fp4(frame.payload[4:], count)
                    key = (target_id, frame.sequence)
                    with self.condition:
                        expected = self.expected.get(key)
                        if expected is None or key in self.acknowledged:
                            raise ValueError("unexpected or duplicate peer result")
                        if count != NODES or actual != expected:
                            raise ValueError("origin-side result verification failed")
                        self.acknowledged.add(key)
                        self.condition.notify_all()
                else:
                    raise ValueError(f"unexpected broker frame type {frame.frame_type}")
        except Exception as exc:
            if not self.stop_event.is_set() and not self.all_done_event.is_set():
                with self.condition:
                    self.errors.append(f"{type(exc).__name__}: {exc}")
                    self.condition.notify_all()
                print("MF_PEER_WORKER_READER_ERROR", self.worker_id, repr(exc), flush=True)

    def run(self) -> None:
        if not 1 <= self.worker_id <= WORKERS:
            raise ValueError("worker ID out of range")
        self.sock = socket.create_connection((self.host, self.port), timeout=90)
        self.sock.settimeout(180)
        self.safe_send(Frame(HELLO, self.worker_id, 0, bytes([self.worker_id])))

        thread = threading.Thread(target=self.reader, daemon=True)
        thread.start()

        if not self.ready_event.wait(90):
            raise TimeoutError("coordinator READY timeout")

        for sequence in range(ROUNDS):
            for target_id in range(1, WORKERS + 1):
                if target_id == self.worker_id:
                    continue
                values = input_values(self.worker_id, target_id, sequence)
                key = (target_id, sequence)
                with self.condition:
                    self.expected[key] = compute_values(
                        values, target_id, self.worker_id, sequence
                    )
                payload = (
                    struct.pack("!BI", target_id, NODES) + pack_fp4(values)
                )
                self.safe_send(Frame(PEER_DATA, self.worker_id, sequence, payload))

        required = TASKS_PER_WORKER
        deadline = time.monotonic() + 180
        with self.condition:
            while len(self.acknowledged) < required or self.inbound_tasks < required:
                if self.errors:
                    raise RuntimeError("; ".join(self.errors))
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(
                        f"peer exchange timeout: ACKS={len(self.acknowledged)} "
                        f"INBOUND={self.inbound_tasks}"
                    )
                self.condition.wait(min(remaining, 1.0))

        self.safe_send(Frame(DONE, self.worker_id, ROUNDS, b"complete"))
        if not self.all_done_event.wait(90):
            raise TimeoutError("coordinator ALL_DONE timeout")

        self.stop_event.set()
        try:
            self.sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        thread.join(timeout=3)
        self.sock.close()

        elapsed = time.perf_counter() - self.started
        print(
            "MF_PEER_WORKER_SUMMARY",
            "WORKER", self.worker_id,
            "SENT", required,
            "RECEIVED", self.inbound_tasks,
            "VERIFIED_RESULTS", len(self.acknowledged),
            "SECONDS", round(elapsed, 3),
            flush=True,
        )
        if self.errors or self.inbound_tasks != required or len(self.acknowledged) != required:
            raise SystemExit(1)
        print("MF_FRAMED_PEER_WORKER_PASS", self.worker_id, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("coordinator", "worker"))
    parser.add_argument("--id", type=int, default=0)
    parser.add_argument("--host", default="")
    parser.add_argument("--port", type=int, default=0)
    args = parser.parse_args()

    if args.mode == "coordinator":
        FramedPeerBroker().run()
    else:
        if not args.host or not args.port:
            parser.error("worker mode requires --host and --port")
        FramedPeerWorker(args.id, args.host, args.port).run()


if __name__ == "__main__":
    main()

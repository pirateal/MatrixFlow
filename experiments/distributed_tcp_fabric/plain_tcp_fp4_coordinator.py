#!/usr/bin/env python3
"""Independent plain-Python TCP baseline for the MatrixFlow packed-FP4 task."""

from __future__ import annotations

import hashlib
import socket
import struct
import threading
import time

MAGIC = b"PTCP"
VERSION = 1
HEADER = struct.Struct("!4sBBHII32s")
MAX_PAYLOAD = 1 << 20

HELLO = 1
TASK = 2
RESULT = 3
DONE = 4
ERROR = 255

HOST = "0.0.0.0"
PORT = 8770
WORKER_ID = 2
TASK_BASE = 810000
TASK_COUNT = 512
NODE_COUNT = 32768
WINDOW = 64
PACKED_BYTES = (NODE_COUNT + 1) // 2
SLAB_BYTES = 8 + PACKED_BYTES


def recv_exact(sock: socket.socket, size: int) -> bytes:
    chunks = bytearray()
    while len(chunks) < size:
        part = sock.recv(size - len(chunks))
        if not part:
            raise EOFError(f"TCP stream ended after {len(chunks)} of {size} bytes")
        chunks.extend(part)
    return bytes(chunks)


def send_packet(sock: socket.socket, kind: int, peer_id: int, sequence: int, payload: bytes = b"") -> None:
    if len(payload) > MAX_PAYLOAD:
        raise ValueError("plain TCP payload exceeds limit")
    header = HEADER.pack(
        MAGIC, VERSION, kind, peer_id, sequence, len(payload),
        hashlib.sha256(payload).digest(),
    )
    sock.sendall(header + payload)


def recv_packet(sock: socket.socket) -> tuple[int, int, int, bytes]:
    header = recv_exact(sock, HEADER.size)
    magic, version, kind, peer_id, sequence, length, digest = HEADER.unpack(header)
    if magic != MAGIC or version != VERSION:
        raise ValueError("invalid plain TCP baseline frame header")
    if length > MAX_PAYLOAD:
        raise ValueError("plain TCP baseline payload exceeds limit")
    payload = recv_exact(sock, length)
    if hashlib.sha256(payload).digest() != digest:
        raise ValueError("plain TCP baseline SHA-256 mismatch")
    return kind, peer_id, sequence, payload


def generate_packed_fp4(node_count: int, seed: int) -> bytes:
    if node_count < 0 or node_count % 2:
        raise ValueError("baseline expects a non-negative even FP4 node count")
    output = bytearray(node_count // 2)
    offset = (seed * 3 + 7) & 15
    for pair_index in range(node_count // 2):
        index = pair_index * 2
        high = (index * 13 + offset) & 15
        low = ((index + 1) * 13 + offset) & 15
        output[pair_index] = (high << 4) | low
    return bytes(output)


def transform_packed_fp4(data: bytes, worker_id: int, sequence: int) -> bytes:
    output = bytearray(len(data))
    bias = worker_id + sequence
    for index, packed in enumerate(data):
        high = packed >> 4
        low = packed & 15
        out_high = (high * high + 3 * high + bias) & 15
        out_low = (low * low + 3 * low + bias) & 15
        output[index] = (out_high << 4) | out_low
    return bytes(output)


def run_session(conn: socket.socket) -> None:
    conn.settimeout(180)
    conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    kind, peer_id, sequence, payload = recv_packet(conn)
    if (kind, peer_id, sequence, payload) != (
        HELLO, WORKER_ID, 0, b"PLAIN_TCP_WORKER_READY"
    ):
        raise RuntimeError("plain TCP worker greeting mismatch")
    send_packet(conn, HELLO, 1, 0, b"PLAIN_TCP_COORDINATOR_READY")

    condition = threading.Condition()
    sent_at: dict[int, float] = {}
    sent_count = 0
    received_count = 0
    max_inflight = 0
    sender_errors: list[BaseException] = []
    received_sequences: set[int] = set()
    total_nodes = 0
    result_bytes = 0
    rtts: list[float] = []
    verification_seconds = 0.0

    tx_payload = bytearray(SLAB_BYTES)

    def send_tasks() -> None:
        nonlocal sent_count, max_inflight
        try:
            for task_sequence in range(TASK_COUNT):
                with condition:
                    while len(sent_at) >= WINDOW and not sender_errors:
                        condition.wait()
                    if sender_errors:
                        raise RuntimeError("plain TCP baseline sender aborted") from sender_errors[0]
                    sent_at[task_sequence] = time.perf_counter()
                    sent_count += 1
                    max_inflight = max(max_inflight, len(sent_at))

                task_id = TASK_BASE + task_sequence
                struct.pack_into("!II", tx_payload, 0, task_id, NODE_COUNT)
                tx_payload[8:] = generate_packed_fp4(NODE_COUNT, task_id)
                send_packet(conn, TASK, 1, task_sequence, bytes(tx_payload))

            send_packet(conn, DONE, 1, TASK_COUNT, b"PLAIN_TCP_TASKS_SENT")
        except BaseException as exc:
            with condition:
                sender_errors.append(exc)
                condition.notify_all()
            try:
                conn.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

    process_started = time.process_time()
    started = time.perf_counter()
    sender = threading.Thread(target=send_tasks, name="plain-tcp-downlink", daemon=True)
    sender.start()

    try:
        while received_count < TASK_COUNT:
            kind, peer_id, sequence, payload = recv_packet(conn)
            if kind != RESULT or peer_id != WORKER_ID:
                raise RuntimeError("plain TCP coordinator expected RESULT")
            if len(payload) != SLAB_BYTES:
                raise RuntimeError("plain TCP result payload length mismatch")
            if sequence >= TASK_COUNT or sequence in received_sequences:
                raise RuntimeError("plain TCP duplicate or out-of-range result")

            task_id, count = struct.unpack_from("!II", payload, 0)
            if task_id != TASK_BASE + sequence or count != NODE_COUNT:
                raise RuntimeError("plain TCP result identity/count mismatch")

            verify_started = time.perf_counter()
            expected_input = generate_packed_fp4(NODE_COUNT, task_id)
            expected_output = transform_packed_fp4(expected_input, WORKER_ID, sequence)
            verification_seconds += time.perf_counter() - verify_started
            if payload[8:] != expected_output:
                raise RuntimeError(f"plain TCP FP4 result mismatch for task {task_id}")

            received_sequences.add(sequence)
            total_nodes += count
            result_bytes += len(payload)
            now = time.perf_counter()
            with condition:
                timestamp = sent_at.pop(sequence, None)
                if timestamp is None:
                    raise RuntimeError("plain TCP result has no matching task timestamp")
                rtts.append(now - timestamp)
                received_count += 1
                condition.notify_all()

        kind, peer_id, sequence, worker_stats = recv_packet(conn)
        if kind != DONE or peer_id != WORKER_ID or sequence != TASK_COUNT or len(worker_stats) != 24:
            raise RuntimeError("plain TCP worker completion marker mismatch")
        worker_tasks, worker_nodes, worker_compute, worker_cpu = struct.unpack(
            "!IIdd", worker_stats
        )
        if worker_tasks != TASK_COUNT or worker_nodes != TASK_COUNT * NODE_COUNT:
            raise RuntimeError("plain TCP worker totals mismatch")

        sender.join(timeout=60)
        if sender.is_alive():
            raise TimeoutError("plain TCP sender did not terminate")
        if sender_errors:
            raise RuntimeError("plain TCP sender failed") from sender_errors[0]

        send_packet(conn, DONE, 1, TASK_COUNT, b"PLAIN_TCP_COORDINATOR_FINISH")
        kind, peer_id, sequence, payload = recv_packet(conn)
        if (kind, peer_id, sequence, payload) != (
            DONE, WORKER_ID, TASK_COUNT, b"PLAIN_TCP_WORKER_FINISH"
        ):
            raise RuntimeError("plain TCP final acknowledgement mismatch")
    finally:
        sender.join(timeout=5)

    elapsed = time.perf_counter() - started
    coordinator_cpu = time.process_time() - process_started
    if (
        sent_count != TASK_COUNT
        or received_count != TASK_COUNT
        or len(received_sequences) != TASK_COUNT
        or sent_at
        or total_nodes != TASK_COUNT * NODE_COUNT
        or max_inflight > WINDOW
    ):
        raise RuntimeError("plain TCP baseline totals or fixed-window bound failed")

    sorted_rtt = sorted(rtts)
    p50 = sorted_rtt[len(sorted_rtt) // 2] * 1000.0
    p95 = sorted_rtt[min(len(sorted_rtt) - 1, int(len(sorted_rtt) * 0.95))] * 1000.0
    mean_rtt = sum(rtts) / len(rtts) * 1000.0
    downlink_bytes = TASK_COUNT * SLAB_BYTES
    print(
        "PLAIN_TCP_SUMMARY",
        "TASKS", received_count,
        "FP4_NODES", total_nodes,
        "DOWNLINK_BYTES", downlink_bytes,
        "UPLINK_BYTES", result_bytes,
        "FIXED_WINDOW", WINDOW,
        "MAX_INFLIGHT", max_inflight,
        "MEAN_RTT_MS", round(mean_rtt, 3),
        "P50_RTT_MS", round(p50, 3),
        "P95_RTT_MS", round(p95, 3),
        "WORKER_COMPUTE_SECONDS", round(worker_compute, 6),
        "WORKER_PROCESS_CPU_SECONDS", round(worker_cpu, 6),
        "COORDINATOR_VERIFY_SECONDS", round(verification_seconds, 6),
        "COORDINATOR_PROCESS_CPU_SECONDS", round(coordinator_cpu, 6),
        "SECONDS", round(elapsed, 6),
        "NODES_PER_SECOND", round(total_nodes / elapsed, 2),
        "BIDIRECTIONAL_MBPS", round((downlink_bytes + result_bytes) / elapsed / 1_000_000, 3),
        flush=True,
    )
    print("PLAIN_TCP_BASELINE_PASS", flush=True)


def main() -> int:
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind((HOST, PORT))
    server.listen(1)
    server.settimeout(900)
    print("PLAIN_TCP_COORDINATOR_READY", HOST, PORT, flush=True)
    try:
        conn, address = server.accept()
        print("PLAIN_TCP_CONNECTED", address, flush=True)
        with conn:
            run_session(conn)
    finally:
        server.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

# This baseline is intentionally independent of MatrixFlow protocol and native helpers.

# Repeat 3: obtain another relay sample with the same 512-task fixed-window workload.

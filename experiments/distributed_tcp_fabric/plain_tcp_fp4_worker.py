#!/usr/bin/env python3
"""Independent plain-Python TCP FP4 worker. No MatrixFlow imports or native library."""

from __future__ import annotations

import hashlib
import os
import socket
import struct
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

WORKER_ID = 2
TASK_BASE = 810000
TASK_COUNT = 512
NODE_COUNT = 32768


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


def main() -> None:
    host = os.environ["PLAIN_TCP_HOST"]
    port = int(os.environ["PLAIN_TCP_PORT"])
    sock = socket.create_connection((host, port), timeout=90)
    sock.settimeout(180)
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    try:
        send_packet(sock, HELLO, WORKER_ID, 0, b"PLAIN_TCP_WORKER_READY")
        kind, peer_id, sequence, payload = recv_packet(sock)
        if (kind, peer_id, sequence, payload) != (
            HELLO, 1, 0, b"PLAIN_TCP_COORDINATOR_READY"
        ):
            raise RuntimeError("plain TCP coordinator greeting mismatch")

        compute_seconds = 0.0
        process_started = time.process_time()
        started = time.perf_counter()
        received_nodes = 0

        for expected_sequence in range(TASK_COUNT):
            kind, peer_id, sequence, payload = recv_packet(sock)
            if kind != TASK or peer_id != 1 or sequence != expected_sequence:
                raise RuntimeError("plain TCP worker received invalid task frame")
            if len(payload) != 8 + (NODE_COUNT + 1) // 2:
                raise RuntimeError("plain TCP task payload length mismatch")
            task_id, count = struct.unpack_from("!II", payload, 0)
            if task_id != TASK_BASE + sequence or count != NODE_COUNT:
                raise RuntimeError("plain TCP task identity/count mismatch")

            compute_started = time.perf_counter()
            output = transform_packed_fp4(payload[8:], WORKER_ID, sequence)
            compute_seconds += time.perf_counter() - compute_started
            result_payload = struct.pack("!II", task_id, count) + output
            send_packet(sock, RESULT, WORKER_ID, sequence, result_payload)
            received_nodes += count

        kind, peer_id, sequence, payload = recv_packet(sock)
        if (kind, peer_id, sequence, payload) != (
            DONE, 1, TASK_COUNT, b"PLAIN_TCP_TASKS_SENT"
        ):
            raise RuntimeError("plain TCP task-stream completion mismatch")

        worker_cpu = time.process_time() - process_started
        worker_elapsed = time.perf_counter() - started
        stats = struct.pack(
            "!IIdd", TASK_COUNT, received_nodes, compute_seconds, worker_cpu
        )
        send_packet(sock, DONE, WORKER_ID, TASK_COUNT, stats)

        kind, peer_id, sequence, payload = recv_packet(sock)
        if (kind, peer_id, sequence, payload) != (
            DONE, 1, TASK_COUNT, b"PLAIN_TCP_COORDINATOR_FINISH"
        ):
            raise RuntimeError("plain TCP final coordinator marker mismatch")
        send_packet(sock, DONE, WORKER_ID, TASK_COUNT, b"PLAIN_TCP_WORKER_FINISH")
    finally:
        sock.close()

    if received_nodes != TASK_COUNT * NODE_COUNT:
        raise RuntimeError("plain TCP worker node count mismatch")
    print(
        "PLAIN_TCP_WORKER_SUMMARY",
        "TASKS_RECEIVED", TASK_COUNT,
        "RESULTS_SENT", TASK_COUNT,
        "FP4_NODES", received_nodes,
        "COMPUTE_SECONDS", round(compute_seconds, 6),
        "PROCESS_CPU_SECONDS", round(worker_cpu, 6),
        "ELAPSED_SECONDS", round(worker_elapsed, 6),
        flush=True,
    )
    print("PLAIN_TCP_WORKER_PASS", flush=True)


if __name__ == "__main__":
    main()

# Baseline worker deliberately uses only the Python standard library and TCP sockets.

# Run this baseline independently of the MatrixFlow transport implementation.

# Paired-run baseline session uses fixed 64 outstanding task credits.

# Repeat 2: collect another independent relay sample for the plain TCP baseline.

# Baseline workflow now runs under its dedicated workflow entry.

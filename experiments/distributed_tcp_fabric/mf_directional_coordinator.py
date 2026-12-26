#!/usr/bin/env python3
"""Credit-driven, full-duplex FP4 streaming using reusable caller-owned memory slabs."""

from __future__ import annotations

import socket
import struct
import threading
import time

from mf_tcp_protocol import (
    DONE,
    HELLO,
    RESULT,
    TASK,
    Frame,
    NATIVE_ENABLED,
    generate_fp4_pattern_into,
    recv_frame,
    recv_frame_into,
    send_frame,
    send_frame_buffer,
    transform_fp4_packed_into,
)

HOST = "0.0.0.0"
PORT = 8767
WORKER_ID = 2
TASK_BASE = 520000
TASK_COUNT = 128
NODE_COUNT = 32768
WINDOW = 16
PACKED_BYTES = (NODE_COUNT + 1) // 2
SLAB_BYTES = 8 + PACKED_BYTES


def run_session(conn: socket.socket) -> None:
    conn.settimeout(120)
    conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    hello = recv_frame(conn)
    if hello.frame_type != HELLO or hello.peer_id != WORKER_ID or hello.payload != b"MF_DIRECTIONAL_WORKER_READY":
        raise RuntimeError("directional worker HELLO mismatch")
    send_frame(conn, Frame(HELLO, 1, 0, b"MF_DIRECTIONAL_COORDINATOR_READY"))

    condition = threading.Condition()
    credits = WINDOW
    sent_count = 0
    received_count = 0
    max_inflight = 0
    send_errors: list[BaseException] = []
    received_ids: set[int] = set()
    rx_slab = bytearray(SLAB_BYTES)
    tx_slab = bytearray(SLAB_BYTES)
    expected_input = bytearray(PACKED_BYTES)
    expected_output = bytearray(PACKED_BYTES)

    def send_tasks() -> None:
        nonlocal credits, sent_count, max_inflight
        try:
            for sequence in range(TASK_COUNT):
                with condition:
                    while credits == 0:
                        condition.wait()
                    if send_errors:
                        raise RuntimeError("directional sender aborted after error") from send_errors[0]
                    credits -= 1
                    sent_count += 1
                    max_inflight = max(max_inflight, sent_count - received_count)

                task_id = TASK_BASE + sequence
                struct.pack_into("!II", tx_slab, 0, task_id, NODE_COUNT)
                generate_fp4_pattern_into(memoryview(tx_slab)[8:], NODE_COUNT, task_id)
                send_frame_buffer(
                    conn, TASK, 1, sequence, memoryview(tx_slab)[:SLAB_BYTES]
                )

            send_frame(conn, Frame(DONE, 1, TASK_COUNT, b"MF_TASKS_SENT"))
        except BaseException as exc:
            with condition:
                send_errors.append(exc)
                condition.notify_all()
            try:
                conn.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

    started = time.perf_counter()
    sender = threading.Thread(target=send_tasks, name="mf-downlink-sender", daemon=True)
    sender.start()

    total_nodes = 0
    result_bytes = 0
    try:
        while received_count < TASK_COUNT:
            frame = recv_frame_into(conn, rx_slab)
            if frame.frame_type != RESULT or frame.peer_id != WORKER_ID:
                raise RuntimeError("expected directional FP4 RESULT frame")
            if len(frame.payload) != SLAB_BYTES:
                raise RuntimeError("directional result payload size mismatch")

            task_id, count = struct.unpack_from("!II", frame.payload, 0)
            if (
                frame.sequence >= TASK_COUNT
                or task_id != TASK_BASE + frame.sequence
                or count != NODE_COUNT
                or task_id in received_ids
            ):
                raise RuntimeError("directional result identity/count mismatch")

            expected_input = bytearray(PACKED_BYTES)
            expected_output = bytearray(PACKED_BYTES)
            generate_fp4_pattern_into(expected_input, NODE_COUNT, task_id)
            transform_fp4_packed_into(
                expected_input, expected_output, NODE_COUNT, WORKER_ID, frame.sequence
            )
            if frame.payload[8:] != memoryview(expected_output):
                raise RuntimeError(f"FP4 result mismatch for task {task_id}")

            received_ids.add(task_id)
            total_nodes += count
            result_bytes += len(frame.payload)

            # A verified result returns one unit of downlink credit.
            with condition:
                received_count += 1
                credits += 1
                condition.notify()

        done = recv_frame_into(conn, rx_slab)
        if (
            done.frame_type != DONE
            or done.peer_id != WORKER_ID
            or done.sequence != TASK_COUNT
            or bytes(done.payload) != b"MF_WORKER_DONE"
        ):
            raise RuntimeError("directional worker completion marker mismatch")
    finally:
        sender.join(timeout=15)

    if sender.is_alive():
        raise TimeoutError("directional downlink sender did not terminate")
    if send_errors:
        raise RuntimeError("directional downlink sender failed") from send_errors[0]

    elapsed = time.perf_counter() - started
    expected_bytes = TASK_COUNT * SLAB_BYTES
    if (
        sent_count != TASK_COUNT
        or received_count != TASK_COUNT
        or total_nodes != TASK_COUNT * NODE_COUNT
        or len(received_ids) != TASK_COUNT
        or max_inflight > WINDOW
    ):
        raise RuntimeError("directional streaming totals or credit-window bound failed")

    print(
        "MF_DIRECTIONAL_SUMMARY",
        "TASKS_SENT", sent_count,
        "RESULTS_VERIFIED", received_count,
        "FP4_NODES", total_nodes,
        "UPLINK_BYTES", result_bytes,
        "DOWNLINK_BYTES", expected_bytes,
        "MAX_INFLIGHT", max_inflight,
        "WINDOW", WINDOW,
        "SECONDS", round(elapsed, 6),
        "NODES_PER_SECOND", round(total_nodes / elapsed, 2),
        "BIDIRECTIONAL_MBPS", round((expected_bytes + result_bytes) / elapsed / 1_000_000, 3),
        flush=True,
    )
    print("MF_DIRECTIONAL_MEMORY_STREAM_PASS", flush=True)


def main() -> int:
    if not NATIVE_ENABLED:
        raise SystemExit("native MatrixFlow C transport is required")
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind((HOST, PORT))
    server.listen(1)
    server.settimeout(900)
    print("MF_DIRECTIONAL_COORDINATOR_READY", HOST, PORT, flush=True)
    try:
        conn, address = server.accept()
        print("MF_DIRECTIONAL_CONNECTED", address, flush=True)
        with conn:
            run_session(conn)
    finally:
        server.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

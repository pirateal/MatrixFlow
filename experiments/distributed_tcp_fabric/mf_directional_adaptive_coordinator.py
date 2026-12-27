#!/usr/bin/env python3
"""Adaptive AIMD credit-window coordinator for full-duplex MatrixFlow FP4 streaming."""

from __future__ import annotations

import socket
import struct
import threading
import time

from mf_directional_credit import AdaptiveCreditController
from mf_tcp_protocol import (
    DONE, HELLO, RESULT, TASK, Frame, NATIVE_ENABLED,
    generate_fp4_pattern_into, recv_frame, recv_frame_into,
    send_frame, send_frame_buffer, transform_fp4_packed_into,
)

HOST = "0.0.0.0"
PORT = 8769
WORKER_ID = 2
TASK_BASE = 810000
TASK_COUNT = 512
NODE_COUNT = 32768
MIN_WINDOW = 8
START_WINDOW = 16
MAX_WINDOW = 128
CPU_WORKERS = 4
PACKED_BYTES = (NODE_COUNT + 1) // 2
SLAB_BYTES = 8 + PACKED_BYTES


def run_session(conn: socket.socket) -> None:
    conn.settimeout(180)
    conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    hello = recv_frame(conn)
    if (
        hello.frame_type != HELLO
        or hello.peer_id != WORKER_ID
        or hello.payload != b"MF_ADAPTIVE_CREDIT_WORKER_READY"
    ):
        raise RuntimeError("adaptive credit worker HELLO mismatch")

    config = struct.pack(
        "!IIIII", TASK_COUNT, NODE_COUNT, MIN_WINDOW, START_WINDOW, MAX_WINDOW
    )
    send_frame(conn, Frame(HELLO, 1, 0, config))
    ready = recv_frame(conn)
    if (
        ready.frame_type != HELLO
        or ready.peer_id != WORKER_ID
        or ready.payload != b"MF_ADAPTIVE_CREDIT_WORKER_CONFIGURED"
    ):
        raise RuntimeError("adaptive credit worker configuration mismatch")

    controller = AdaptiveCreditController(
        min_window=MIN_WINDOW,
        max_window=MAX_WINDOW,
        window=START_WINDOW,
    )
    condition = threading.Condition()
    sent_timestamps: dict[int, float] = {}
    sent_count = 0
    received_count = 0
    max_inflight = 0
    max_worker_busy = 0
    send_errors: list[BaseException] = []

    rx_slab = bytearray(SLAB_BYTES)
    tx_slab = bytearray(SLAB_BYTES)
    expected_input = bytearray(PACKED_BYTES)
    expected_output = bytearray(PACKED_BYTES)
    total_nodes = 0
    result_bytes = 0
    rtt_total = 0.0

    def send_tasks() -> None:
        nonlocal sent_count, max_inflight
        try:
            for sequence in range(TASK_COUNT):
                with condition:
                    while len(sent_timestamps) >= controller.window and not send_errors:
                        condition.wait()
                    if send_errors:
                        raise RuntimeError("adaptive credit sender aborted") from send_errors[0]
                    sent_timestamps[sequence] = time.perf_counter()
                    sent_count += 1
                    max_inflight = max(max_inflight, len(sent_timestamps))

                task_id = TASK_BASE + sequence
                struct.pack_into("!II", tx_slab, 0, task_id, NODE_COUNT)
                generate_fp4_pattern_into(memoryview(tx_slab)[8:], NODE_COUNT, task_id)
                send_frame_buffer(
                    conn, TASK, 1, sequence, memoryview(tx_slab)[:SLAB_BYTES]
                )

            send_frame(conn, Frame(DONE, 1, TASK_COUNT, b"MF_ADAPTIVE_TASKS_SENT"))
        except BaseException as exc:
            with condition:
                send_errors.append(exc)
                condition.notify_all()
            try:
                conn.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

    started = time.perf_counter()
    sender = threading.Thread(target=send_tasks, name="mf-adaptive-credit-downlink", daemon=True)
    sender.start()

    received_sequences: set[int] = set()
    while received_count < TASK_COUNT:
        frame = recv_frame_into(conn, rx_slab)
        if frame.frame_type != RESULT or frame.peer_id != WORKER_ID:
            raise RuntimeError("adaptive credit coordinator expected RESULT")
        if len(frame.payload) != SLAB_BYTES:
            raise RuntimeError("adaptive credit result payload size mismatch")
        if frame.flags > MAX_WINDOW:
            raise RuntimeError("worker reported slab occupancy above configured capacity")

        task_id, count = struct.unpack_from("!II", frame.payload, 0)
        sequence = frame.sequence
        if (
            sequence >= TASK_COUNT
            or task_id != TASK_BASE + sequence
            or count != NODE_COUNT
            or sequence in received_sequences
        ):
            raise RuntimeError("adaptive credit result identity/count mismatch")

        generate_fp4_pattern_into(expected_input, NODE_COUNT, task_id)
        transform_fp4_packed_into(
            expected_input, expected_output, NODE_COUNT, WORKER_ID, sequence
        )
        if frame.payload[8:] != memoryview(expected_output):
            raise RuntimeError(f"adaptive credit FP4 mismatch for task {task_id}")

        received_sequences.add(sequence)
        total_nodes += count
        result_bytes += len(frame.payload)
        max_worker_busy = max(max_worker_busy, frame.flags)

        now = time.perf_counter()
        with condition:
            sent_at = sent_timestamps.pop(sequence, None)
            if sent_at is None:
                raise RuntimeError("received a result without a matching in-flight task")
            rtt = now - sent_at
            rtt_total += rtt
            received_count += 1
            before = controller.window
            state = controller.observe(rtt, frame.flags)
            if controller.window != before:
                print(
                    "MF_ADAPTIVE_WINDOW_CHANGE",
                    "FROM", before,
                    "TO", controller.window,
                    "REASON", state["adjustment"],
                    "SRTT_MS", round(float(state["smoothed_rtt_ms"]), 3),
                    "MIN_RTT_MS", round(float(state["minimum_rtt_ms"]), 3),
                    "WORKER_SLOTS", frame.flags,
                    "RESULT", received_count,
                    flush=True,
                )
            if received_count % 64 == 0:
                print(
                    "MF_ADAPTIVE_PROGRESS",
                    "RESULTS", received_count,
                    "WINDOW", controller.window,
                    "INFLIGHT", len(sent_timestamps),
                    "SRTT_MS", round(float(state["smoothed_rtt_ms"]), 3),
                    "WORKER_SLOTS", frame.flags,
                    flush=True,
                )
            condition.notify_all()

    phase_done = recv_frame_into(conn, rx_slab)
    if (
        phase_done.frame_type != DONE
        or phase_done.peer_id != WORKER_ID
        or phase_done.sequence != TASK_COUNT
        or bytes(phase_done.payload) != b"MF_ADAPTIVE_WORKER_DONE"
    ):
        raise RuntimeError("adaptive credit worker completion marker mismatch")

    sender.join(timeout=60)
    if sender.is_alive():
        raise TimeoutError("adaptive credit sender did not finish")
    if send_errors:
        raise RuntimeError("adaptive credit sender failed") from send_errors[0]

    send_frame(conn, Frame(DONE, 1, TASK_COUNT, b"MF_ADAPTIVE_FINISH"))
    final = recv_frame(conn)
    if (
        final.frame_type != DONE
        or final.peer_id != WORKER_ID
        or final.sequence != TASK_COUNT
        or final.payload != b"MF_ADAPTIVE_WORKER_FINISH"
    ):
        raise RuntimeError("adaptive credit final handshake mismatch")

    elapsed = time.perf_counter() - started
    if (
        sent_count != TASK_COUNT
        or received_count != TASK_COUNT
        or len(received_sequences) != TASK_COUNT
        or sent_timestamps
        or total_nodes != TASK_COUNT * NODE_COUNT
        or max_inflight > MAX_WINDOW
    ):
        raise RuntimeError("adaptive credit totals or outstanding-task bound failed")

    mean_rtt_ms = rtt_total / received_count * 1000.0
    print(
        "MF_ADAPTIVE_CREDIT_SUMMARY",
        "TASKS", received_count,
        "FP4_NODES", total_nodes,
        "DOWNLINK_BYTES", TASK_COUNT * SLAB_BYTES,
        "UPLINK_BYTES", result_bytes,
        "START_WINDOW", START_WINDOW,
        "FINAL_WINDOW", controller.window,
        "MIN_WINDOW", MIN_WINDOW,
        "MAX_WINDOW", MAX_WINDOW,
        "MAX_INFLIGHT", max_inflight,
        "MAX_WORKER_SLOTS", max_worker_busy,
        "MEAN_RTT_MS", round(mean_rtt_ms, 3),
        "SRTT_MS", round(float(controller.smoothed_rtt or 0.0) * 1000.0, 3),
        "SECONDS", round(elapsed, 6),
        "NODES_PER_SECOND", round(total_nodes / elapsed, 2),
        "BIDIRECTIONAL_MBPS",
        round((TASK_COUNT * SLAB_BYTES + result_bytes) / elapsed / 1_000_000, 3),
        "ADJUSTMENTS", len(controller.adjustments),
        flush=True,
    )
    for before, after, reason in controller.adjustments:
        print("MF_ADAPTIVE_HISTORY", before, after, reason, flush=True)
    print("MF_ADAPTIVE_CREDIT_PASS", flush=True)


def main() -> int:
    if not NATIVE_ENABLED:
        raise SystemExit("native MatrixFlow C transport is required")
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind((HOST, PORT))
    server.listen(1)
    server.settimeout(900)
    print("MF_ADAPTIVE_CREDIT_COORDINATOR_READY", HOST, PORT, flush=True)
    try:
        conn, address = server.accept()
        print("MF_ADAPTIVE_CREDIT_CONNECTED", address, flush=True)
        with conn:
            run_session(conn)
    finally:
        server.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Same-session directional FP4 window-size sweep with bounded memory credits."""

from __future__ import annotations

import socket
import struct
import threading
import time

from mf_tcp_protocol import (
    DONE, HELLO, RESULT, TASK, Frame, NATIVE_ENABLED,
    generate_fp4_pattern_into, recv_frame, recv_frame_into,
    send_frame, send_frame_buffer, transform_fp4_packed_into,
)

HOST = "0.0.0.0"
PORT = 8768
WORKER_ID = 2
TASK_BASE = 630000
TASKS_PER_PHASE = 256
NODE_COUNT = 32768
WINDOW_SEQUENCE = (32, 64, 128, 256, 256, 128, 64, 32)
MAX_WINDOW = max(WINDOW_SEQUENCE)
PACKED_BYTES = (NODE_COUNT + 1) // 2
SLAB_BYTES = 8 + PACKED_BYTES


def run_phase(conn: socket.socket, phase_id: int, window: int, rx_slab: bytearray,
              tx_slab: bytearray, expected_input: bytearray,
              expected_output: bytearray) -> dict[str, float | int]:
    config = struct.pack("!IIII", phase_id, window, TASKS_PER_PHASE, NODE_COUNT)
    send_frame(conn, Frame(HELLO, 1, phase_id, config))
    ready = recv_frame(conn)
    if (
        ready.frame_type != HELLO
        or ready.peer_id != WORKER_ID
        or ready.sequence != phase_id
        or ready.payload != b"MF_DIRECTIONAL_PHASE_READY"
    ):
        raise RuntimeError("worker did not acknowledge directional window phase")

    condition = threading.Condition()
    credits = window
    sent_count = 0
    received_count = 0
    max_inflight = 0
    errors: set[BaseException] = set()
    received_sequences: set[int] = set()

    def send_tasks() -> None:
        nonlocal credits, sent_count, max_inflight
        try:
            for sequence in range(TASKS_PER_PHASE):
                with condition:
                    while credits == 0 and not errors:
                        condition.wait()
                    if errors:
                        raise RuntimeError("directional sweep sender aborted") from next(iter(errors))
                    credits -= 1
                    sent_count += 1
                    max_inflight = max(max_inflight, sent_count - received_count)

                task_id = TASK_BASE + phase_id * 1000 + sequence
                struct.pack_into("!II", tx_slab, 0, task_id, NODE_COUNT)
                generate_fp4_pattern_into(memoryview(tx_slab)[8:], NODE_COUNT, task_id)
                send_frame_buffer(conn, TASK, 1, sequence, memoryview(tx_slab)[:SLAB_BYTES])
            send_frame(conn, Frame(DONE, 1, phase_id, b"MF_TASKS_SENT"))
        except BaseException as exc:
            with condition:
                errors.add(exc)
                condition.notify_all()
            try:
                conn.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

    started = time.perf_counter()
    sender = threading.Thread(target=send_tasks, name=f"mf-window-{window}-downlink", daemon=True)
    sender.start()

    total_nodes = 0
    result_bytes = 0
    while received_count < TASKS_PER_PHASE:
        frame = recv_frame_into(conn, rx_slab)
        if frame.frame_type != RESULT or frame.peer_id != WORKER_ID:
            raise RuntimeError("directional window sweep expected RESULT")
        if len(frame.payload) != SLAB_BYTES:
            raise RuntimeError("directional sweep result payload length mismatch")

        task_id, count = struct.unpack_from("!II", frame.payload, 0)
        sequence = frame.sequence
        if (
            sequence >= TASKS_PER_PHASE
            or task_id != TASK_BASE + phase_id * 1000 + sequence
            or count != NODE_COUNT
            or sequence in received_sequences
        ):
            raise RuntimeError("directional sweep result identity/count mismatch")

        generate_fp4_pattern_into(expected_input, NODE_COUNT, task_id)
        transform_fp4_packed_into(
            expected_input, expected_output, NODE_COUNT, WORKER_ID, sequence
        )
        if frame.payload[8:] != memoryview(expected_output):
            raise RuntimeError(f"directional sweep FP4 output mismatch: phase {phase_id}, task {sequence}")

        received_sequences.add(sequence)
        total_nodes += count
        result_bytes += len(frame.payload)
        with condition:
            received_count += 1
            credits += 1
            condition.notify()

    phase_done = recv_frame_into(conn, rx_slab)
    if (
        phase_done.frame_type != DONE
        or phase_done.peer_id != WORKER_ID
        or phase_done.sequence != phase_id
        or bytes(phase_done.payload) != b"MF_PHASE_DONE"
    ):
        raise RuntimeError("directional window worker phase completion mismatch")

    sender.join(timeout=30)
    if sender.is_alive():
        raise TimeoutError("directional window sender did not finish")
    if errors:
        raise RuntimeError("directional window sender failed") from next(iter(errors))

    elapsed = time.perf_counter() - started
    if (
        sent_count != TASKS_PER_PHASE
        or received_count != TASKS_PER_PHASE
        or len(received_sequences) != TASKS_PER_PHASE
        or max_inflight > window
        or total_nodes != TASKS_PER_PHASE * NODE_COUNT
    ):
        raise RuntimeError("directional window phase totals or credit bound failed")

    result = {
        "window": window,
        "seconds": elapsed,
        "nodes_per_second": total_nodes / elapsed,
        "bidirectional_mbps": (TASKS_PER_PHASE * SLAB_BYTES + result_bytes) / elapsed / 1_000_000,
        "max_inflight": max_inflight,
    }
    print(
        "MF_DIRECTIONAL_SWEEP_PHASE",
        "PHASE", phase_id,
        "WINDOW", window,
        "TASKS", received_count,
        "MAX_INFLIGHT", max_inflight,
        "SECONDS", round(elapsed, 6),
        "NODES_PER_SECOND", round(result["nodes_per_second"], 2),
        "BIDIRECTIONAL_MBPS", round(result["bidirectional_mbps"], 3),
        flush=True,
    )
    return result


def run_session(conn: socket.socket) -> None:
    conn.settimeout(180)
    conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    hello = recv_frame(conn)
    if hello.frame_type != HELLO or hello.peer_id != WORKER_ID or hello.payload != b"MF_DIRECTIONAL_SWEEP_WORKER_READY":
        raise RuntimeError("directional sweep worker HELLO mismatch")
    send_frame(conn, Frame(HELLO, 1, 0, b"MF_DIRECTIONAL_SWEEP_COORDINATOR_READY"))

    rx_slab = bytearray(SLAB_BYTES)
    tx_slab = bytearray(SLAB_BYTES)
    expected_input = bytearray(PACKED_BYTES)
    expected_output = bytearray(PACKED_BYTES)
    all_results = []

    started = time.perf_counter()
    for phase_id, window in enumerate(WINDOW_SEQUENCE, start=1):
        all_results.append(
            run_phase(
                conn, phase_id, window, rx_slab, tx_slab,
                expected_input, expected_output,
            )
        )

    send_frame(conn, Frame(DONE, 1, len(WINDOW_SEQUENCE), b"MF_DIRECTIONAL_SWEEP_FINISH"))
    final = recv_frame(conn)
    if (
        final.frame_type != DONE
        or final.peer_id != WORKER_ID
        or final.sequence != len(WINDOW_SEQUENCE)
        or final.payload != b"MF_DIRECTIONAL_SWEEP_WORKER_DONE"
    ):
        raise RuntimeError("directional sweep final marker mismatch")

    grouped: dict[int, list[float]] = {}
    for result in all_results:
        grouped.setdefault(int(result["window"]), []).append(float(result["nodes_per_second"]))
    total_elapsed = time.perf_counter() - started

    print("MF_DIRECTIONAL_SWEEP_SUMMARY_BEGIN", flush=True)
    for window in (32, 64, 128, 256):
        rates = grouped[window]
        mean_rate = sum(rates) / len(rates)
        print(
            "MF_DIRECTIONAL_SWEEP_RESULT",
            "WINDOW", window,
            "REPEATS", len(rates),
            "MEAN_NODES_PER_SECOND", round(mean_rate, 2),
            "BEST_NODES_PER_SECOND", round(max(rates), 2),
            flush=True,
        )
    print(
        "MF_DIRECTIONAL_SWEEP_TOTAL",
        "PHASES", len(all_results),
        "TASKS", len(all_results) * TASKS_PER_PHASE,
        "FP4_NODES", len(all_results) * TASKS_PER_PHASE * NODE_COUNT,
        "SECONDS", round(total_elapsed, 6),
        flush=True,
    )
    print("MF_DIRECTIONAL_WINDOW_SWEEP_PASS", flush=True)


def main() -> int:
    if not NATIVE_ENABLED:
        raise SystemExit("native MatrixFlow C transport is required")
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind((HOST, PORT))
    server.listen(1)
    server.settimeout(900)
    print("MF_DIRECTIONAL_SWEEP_COORDINATOR_READY", HOST, PORT, flush=True)
    try:
        conn, address = server.accept()
        print("MF_DIRECTIONAL_SWEEP_CONNECTED", address, flush=True)
        with conn:
            run_session(conn)
    finally:
        server.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

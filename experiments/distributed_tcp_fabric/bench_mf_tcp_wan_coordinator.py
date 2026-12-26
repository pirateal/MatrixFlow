#!/usr/bin/env python3
"""Compare Python and native-C MatrixFlow frames on one remote TCP session."""

from __future__ import annotations

import math
import socket
import statistics
import time

from mf_tcp_protocol import (
    ACK, DONE, HELLO, TASK, Frame,
    recv_frame, recv_frame_python,
    send_frame, send_frame_python,
)

HOST = "0.0.0.0"
PORT = 8766
WORKER_ID = 2
PAYLOAD_SIZES = (0, 64, 256, 1024, 4096)
REPEATS = 3
ITERATIONS = 80


def payload_for(sequence: int, size: int) -> bytes:
    return bytes((index * 17 + sequence * 13 + size * 7 + 3) & 0xFF for index in range(size))


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, math.ceil(fraction * len(ordered)) - 1))
    return ordered[index]


def main() -> None:
    python_pair = (send_frame_python, recv_frame_python)
    native_pair = (send_frame, recv_frame)
    if not __import__("mf_tcp_protocol").NATIVE_ENABLED:
        raise SystemExit("native C library is not loaded")

    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind((HOST, PORT))
    server.listen(1)
    server.settimeout(900)
    print("MF_WAN_BENCH_LISTENING", HOST, PORT, flush=True)

    conn, address = server.accept()
    server.close()
    with conn:
        conn.settimeout(90)
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        print("MF_WAN_BENCH_CONNECTED", address, flush=True)

        hello = recv_frame_python(conn)
        if hello.frame_type != HELLO or hello.peer_id != WORKER_ID or hello.payload != b"MF_WAN_WORKER_READY":
            raise RuntimeError("worker hello did not match")
        send_frame_python(conn, Frame(HELLO, 1, 0, b"MF_WAN_COORDINATOR_READY"))

        active_mode = "python"
        sender, receiver = python_pair
        command_sequence = 1
        task_sequence = 1
        stats: dict[tuple[int, str], list[float]] = {
            (size, mode): []
            for size in PAYLOAD_SIZES
            for mode in ("python", "native-c")
        }
        batch_rates: dict[tuple[int, str], list[float]] = {
            (size, mode): []
            for size in PAYLOAD_SIZES
            for mode in ("python", "native-c")
        }

        for payload_size in PAYLOAD_SIZES:
            for repeat in range(REPEATS):
                mode_order = ("python", "native-c") if repeat % 2 == 0 else ("native-c", "python")
                for target_mode in mode_order:
                    control = (
                        f"MF_WAN_BEGIN|{target_mode}|{payload_size}|{ITERATIONS}|{repeat}"
                    ).encode("ascii")
                    sender(conn, Frame(HELLO, 1, command_sequence, control))
                    command_id = command_sequence
                    command_sequence += 1

                    if target_mode == "native-c":
                        sender, receiver = native_pair
                    else:
                        sender, receiver = python_pair
                    active_mode = target_mode

                    ready = receiver(conn)
                    if (
                        ready.frame_type != HELLO
                        or ready.peer_id != WORKER_ID
                        or ready.sequence != command_id
                        or ready.payload != f"MF_WAN_READY|{target_mode}".encode("ascii")
                    ):
                        raise RuntimeError("worker mode-switch acknowledgement mismatch")

                    batch_latencies = []
                    batch_start = time.perf_counter()
                    for _ in range(ITERATIONS):
                        sequence = task_sequence
                        task_sequence += 1
                        payload = payload_for(sequence, payload_size)
                        tick = time.perf_counter()
                        sender(conn, Frame(TASK, 1, sequence, payload))
                        response = receiver(conn)
                        latency_ms = (time.perf_counter() - tick) * 1000.0

                        if (
                            response.frame_type != ACK
                            or response.peer_id != WORKER_ID
                            or response.sequence != sequence
                            or response.payload != payload
                        ):
                            raise RuntimeError(
                                f"round-trip verification failed mode={target_mode} seq={sequence}"
                            )
                        batch_latencies.append(latency_ms)

                    elapsed = time.perf_counter() - batch_start
                    stats[(payload_size, target_mode)].extend(batch_latencies)
                    batch_rates[(payload_size, target_mode)].append(ITERATIONS / elapsed)
                    print(
                        "MF_WAN_BATCH",
                        f"mode={target_mode}",
                        f"payload={payload_size}",
                        f"repeat={repeat + 1}",
                        f"rtt_p50_ms={statistics.median(batch_latencies):.4f}",
                        f"rtt_p95_ms={percentile(batch_latencies, 0.95):.4f}",
                        f"roundtrips_per_second={ITERATIONS / elapsed:.2f}",
                        flush=True,
                    )

        sender(conn, Frame(DONE, 1, command_sequence, b"MF_WAN_FINISH"))
        finished = receiver(conn)
        if (
            finished.frame_type != DONE
            or finished.peer_id != WORKER_ID
            or finished.sequence != command_sequence
            or finished.payload != b"MF_WAN_FINISH_ACK"
        ):
            raise RuntimeError("worker final acknowledgement mismatch")

        print("MF_WAN_BENCH_SUMMARY_BEGIN", flush=True)
        for payload_size in PAYLOAD_SIZES:
            py = stats[(payload_size, "python")]
            native = stats[(payload_size, "native-c")]
            py_p50 = statistics.median(py)
            native_p50 = statistics.median(native)
            py_p95 = percentile(py, 0.95)
            native_p95 = percentile(native, 0.95)
            improvement = (py_p50 - native_p50) / py_p50 * 100.0
            py_rate = statistics.median(batch_rates[(payload_size, "python")])
            native_rate = statistics.median(batch_rates[(payload_size, "native-c")])
            rate_change = (native_rate / py_rate - 1.0) * 100.0
            print(
                "MF_WAN_RESULT",
                f"payload={payload_size}",
                f"python_p50_ms={py_p50:.4f}",
                f"native_p50_ms={native_p50:.4f}",
                f"p50_change_pct={improvement:.2f}",
                f"python_p95_ms={py_p95:.4f}",
                f"native_p95_ms={native_p95:.4f}",
                f"python_roundtrips_per_second={py_rate:.2f}",
                f"native_roundtrips_per_second={native_rate:.2f}",
                f"throughput_change_pct={rate_change:.2f}",
                flush=True,
            )

        print(
            "MF_WAN_BENCH_PASS",
            f"payload_sizes={','.join(str(x) for x in PAYLOAD_SIZES)}",
            f"repeats={REPEATS}",
            f"iterations_per_batch={ITERATIONS}",
            f"total_roundtrips={len(PAYLOAD_SIZES) * REPEATS * 2 * ITERATIONS}",
            f"last_mode={active_mode}",
            flush=True,
        )


if __name__ == "__main__":
    main()

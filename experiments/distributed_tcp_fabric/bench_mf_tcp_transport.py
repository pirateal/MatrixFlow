#!/usr/bin/env python3
"""Compare Python and native-C MatrixFlow framed round trips over a local socketpair."""

from __future__ import annotations

import argparse
import socket
import statistics
import threading
import time

from mf_tcp_protocol import (
    ACK,
    TASK,
    Frame,
    NATIVE_ENABLED,
    recv_frame,
    recv_frame_python,
    send_frame,
    send_frame_python,
)


def measure(label, sender, receiver, iterations, payload_size):
    left, right = socket.socketpair()
    payload = bytes((index * 17 + 3) & 0xFF for index in range(payload_size))
    errors = []

    def echo_server():
        try:
            for sequence in range(iterations):
                frame = receiver(right)
                if frame.frame_type != TASK or frame.sequence != sequence or frame.payload != payload:
                    raise RuntimeError("echo server received an invalid frame")
                sender(right, Frame(ACK, 0, sequence, frame.payload))
        except BaseException as exc:
            errors.append(exc)

    thread = threading.Thread(target=echo_server, daemon=True)
    thread.start()
    latencies_ms = []
    started = time.perf_counter()
    try:
        for sequence in range(iterations):
            frame = Frame(TASK, 1, sequence, payload)
            tick = time.perf_counter()
            sender(left, frame)
            response = receiver(left)
            latencies_ms.append((time.perf_counter() - tick) * 1000.0)
            if response.frame_type != ACK or response.sequence != sequence or response.payload != payload:
                raise RuntimeError("echo client received an invalid frame")
    finally:
        left.close()
        right.close()
        thread.join(timeout=10)

    if thread.is_alive():
        raise RuntimeError("echo server did not terminate")
    if errors:
        raise errors[0]

    elapsed = time.perf_counter() - started
    ordered = sorted(latencies_ms)
    p50 = statistics.median(ordered)
    p95 = ordered[min(len(ordered) - 1, int(len(ordered) * 0.95))]
    print(
        f"MF_TCP_BENCH {label} iterations={iterations} payload={payload_size} "
        f"rtt_p50_ms={p50:.6f} rtt_p95_ms={p95:.6f} "
        f"roundtrips_per_second={iterations / elapsed:.1f}",
        flush=True,
    )
    return p50, p95, iterations / elapsed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--iterations", type=int, default=2000)
    parser.add_argument("--payload", type=int, default=256)
    args = parser.parse_args()

    if args.iterations < 10 or args.payload < 0:
        raise SystemExit("iterations must be >= 10 and payload must be >= 0")
    print("MF_TCP_NATIVE_ENABLED", int(NATIVE_ENABLED), flush=True)
    if not NATIVE_ENABLED:
        raise SystemExit("native C library is not loaded")

    python_result = measure(
        "python", send_frame_python, recv_frame_python, args.iterations, args.payload
    )
    native_result = measure(
        "native-c", send_frame, recv_frame, args.iterations, args.payload
    )
    if any(value <= 0 for value in python_result + native_result):
        raise SystemExit("invalid benchmark measurement")


if __name__ == "__main__":
    main()

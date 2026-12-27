#!/usr/bin/env python3
"""Remote worker for the same-connection Python/native-C WAN benchmark."""

from __future__ import annotations

import os
import socket

from mf_tcp_protocol import (
    ACK, DONE, HELLO, TASK, Frame,
    NATIVE_ENABLED, recv_frame, recv_frame_python,
    send_frame, send_frame_python,
)


def payload_for(sequence: int, size: int) -> bytes:
    return bytes((index * 17 + sequence * 13 + size * 7 + 3) & 0xFF for index in range(size))


def main() -> None:
    if not NATIVE_ENABLED:
        raise SystemExit("native C library is not loaded on the worker")

    host = os.environ["MF_WAN_TCP_HOST"]
    port = int(os.environ["MF_WAN_TCP_PORT"])
    python_pair = (send_frame_python, recv_frame_python)
    native_pair = (send_frame, recv_frame)
    active_sender, active_receiver = python_pair

    with socket.create_connection((host, port), timeout=90) as sock:
        sock.settimeout(90)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        send_frame_python(sock, Frame(HELLO, 2, 0, b"MF_WAN_WORKER_READY"))
        reply = recv_frame_python(sock)
        if reply.frame_type != HELLO or reply.peer_id != 1 or reply.payload != b"MF_WAN_COORDINATOR_READY":
            raise RuntimeError("coordinator hello did not match")

        expected_sequence = 1
        while True:
            command = active_receiver(sock)
            if command.frame_type == DONE and command.payload == b"MF_WAN_FINISH":
                active_sender(sock, Frame(DONE, 2, command.sequence, b"MF_WAN_FINISH_ACK"))
                break

            if command.frame_type != HELLO or command.peer_id != 1:
                raise RuntimeError("expected benchmark mode command")
            try:
                prefix, mode, payload_size_text, iterations_text, repeat_text = command.payload.decode("ascii").split("|")
                payload_size = int(payload_size_text)
                iterations = int(iterations_text)
                int(repeat_text)
            except (ValueError, UnicodeDecodeError) as exc:
                raise RuntimeError("malformed benchmark mode command") from exc

            if prefix != "MF_WAN_BEGIN" or mode not in ("python", "native-c"):
                raise RuntimeError("unsupported benchmark mode command")
            if payload_size not in (0, 64, 256, 1024, 4096) or not 1 <= iterations <= 1000:
                raise RuntimeError("benchmark command is outside allowed limits")

            if mode == "native-c":
                active_sender, active_receiver = native_pair
            else:
                active_sender, active_receiver = python_pair

            active_sender(
                sock,
                Frame(HELLO, 2, command.sequence, f"MF_WAN_READY|{mode}".encode("ascii")),
            )
            for _ in range(iterations):
                request = active_receiver(sock)
                if (
                    request.frame_type != TASK
                    or request.peer_id != 1
                    or request.sequence != expected_sequence
                    or request.payload != payload_for(expected_sequence, payload_size)
                ):
                    raise RuntimeError(f"request validation failed seq={expected_sequence}")
                active_sender(
                    sock,
                    Frame(ACK, 2, expected_sequence, request.payload),
                )
                expected_sequence += 1

    print("MF_WAN_WORKER_PASS", f"verified_roundtrips={expected_sequence - 1}", flush=True)


if __name__ == "__main__":
    main()

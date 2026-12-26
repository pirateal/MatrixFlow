#!/usr/bin/env python3
"""MatrixFlow framed FP4 worker client used by the distributed TCP fabric test."""

from __future__ import annotations

import hashlib
import os
import pathlib
import socket
import struct
import time

from mf_tcp_protocol import (
    ACK,
    DONE,
    HEARTBEAT,
    HELLO,
    PEER_ACK,
    PEER_DATA,
    RESULT,
    TASK,
    Frame,
    pack_fp4,
    recv_frame,
    send_frame,
    unpack_fp4,
)


def transform(values: list[int], worker: int, sequence: int) -> list[int]:
    return [(value * value + 3 * value + worker + sequence) & 15 for value in values]


def run_worker(worker_id: int, host: str, port: int) -> None:
    rounds = 8
    expected_nodes = 8192
    peer_nodes = 1024
    peer_targets = [dest for dest in range(1, 5) if dest != worker_id]
    pending: dict[int, tuple[int, int, list[int]]] = {}
    completed = 0
    started = time.perf_counter()

    with socket.create_connection((host, port), timeout=90) as sock:
        sock.settimeout(120)
        send_frame(sock, Frame(HELLO, worker_id, 0, bytes([worker_id])))

        # Coordinator-to-worker tasks and worker-to-coordinator results.
        for sequence in range(rounds):
            task = recv_frame(sock)
            if task.frame_type != TASK or task.peer_id != worker_id or task.sequence != sequence:
                raise RuntimeError("invalid coordinator task frame")
            if len(task.payload) < 8:
                raise RuntimeError("short coordinator task payload")
            task_id, count = struct.unpack("!II", task.payload[:8])
            if task_id != ((worker_id << 16) | sequence) or count != expected_nodes:
                raise RuntimeError("coordinator task metadata mismatch")

            values = unpack_fp4(task.payload[8:], count)
            packed_result = pack_fp4(transform(values, worker_id, sequence))
            send_frame(sock, Frame(HEARTBEAT, worker_id, sequence, struct.pack("!I", task_id)))
            result_body = struct.pack("!II", task_id, count) + packed_result
            send_frame(sock, Frame(RESULT, worker_id, sequence, result_body))

            ack = recv_frame(sock)
            expected_ack = struct.pack("!I", task_id) + hashlib.sha256(packed_result).digest()
            if (
                ack.frame_type != ACK
                or ack.peer_id != worker_id
                or ack.sequence != sequence
                or ack.payload != expected_ack
            ):
                raise RuntimeError("coordinator ACK verification failed")
            completed += 1

        send_frame(sock, Frame(DONE, worker_id, rounds, b"core-complete"))
        ready = recv_frame(sock)
        if ready.frame_type != DONE or ready.peer_id != worker_id or ready.payload != b"peer-stage-ready":
            raise RuntimeError("peer-stage readiness marker mismatch")

        # Every peer submits one FP4 task to each of the other three peers.
        for sequence, destination in enumerate(peer_targets):
            values = [
                (index * 11 + worker_id * 3 + destination * 5) & 15
                for index in range(peer_nodes)
            ]
            task_id = (worker_id << 24) | (destination << 16) | sequence
            body = struct.pack("!II", task_id, peer_nodes) + pack_fp4(values)
            send_frame(sock, Frame(PEER_DATA, worker_id, sequence, bytes([destination]) + body))
            pending[destination] = (sequence, task_id, values)

        responses: set[int] = set()
        served: set[int] = set()
        while len(responses) < len(peer_targets) or len(served) < len(peer_targets):
            frame = recv_frame(sock)

            if frame.frame_type == PEER_DATA:
                source = frame.peer_id
                if source not in range(1, 5) or source == worker_id or source in served or len(frame.payload) < 8:
                    raise RuntimeError("invalid or duplicate incoming peer task")
                task_id, count = struct.unpack("!II", frame.payload[:8])
                sequence = frame.sequence
                expected_id = (source << 24) | (worker_id << 16) | sequence
                if task_id != expected_id or count != peer_nodes:
                    raise RuntimeError("incoming peer task identity/count mismatch")

                values = unpack_fp4(frame.payload[8:], count)
                packed_result = pack_fp4(transform(values, worker_id, sequence))
                digest = hashlib.sha256(packed_result).digest()
                ack_payload = (
                    bytes([source])
                    + struct.pack("!II", task_id, count)
                    + packed_result
                    + digest
                )
                send_frame(sock, Frame(PEER_ACK, worker_id, sequence, ack_payload))
                served.add(source)
                print("MF_PEER_TASK_COMPUTED", worker_id, source, sequence, flush=True)

            elif frame.frame_type == PEER_ACK:
                destination = frame.peer_id
                if destination not in pending or destination in responses:
                    raise RuntimeError("unexpected or duplicate peer result")
                sequence, task_id, values = pending[destination]
                if frame.sequence != sequence or len(frame.payload) < 40:
                    raise RuntimeError("peer result frame sequence/length mismatch")

                received_id, count = struct.unpack("!II", frame.payload[:8])
                if received_id != task_id or count != peer_nodes:
                    raise RuntimeError("peer result task identity/count mismatch")
                packed_length = (count + 1) // 2
                packed_result = frame.payload[8 : 8 + packed_length]
                digest = frame.payload[8 + packed_length :]
                if len(digest) != 32 or hashlib.sha256(packed_result).digest() != digest:
                    raise RuntimeError("peer result SHA-256 mismatch")

                actual = unpack_fp4(packed_result, count)
                expected = transform(values, destination, sequence)
                if actual != expected:
                    raise RuntimeError("peer-computed FP4 result mismatch")
                responses.add(destination)
                print("MF_PEER_RESULT_VALIDATED", worker_id, destination, sequence, flush=True)

            else:
                raise RuntimeError("unexpected frame type in peer stage: %s" % frame.frame_type)

        send_frame(sock, Frame(DONE, worker_id, rounds + len(peer_targets), b"peer-stage-complete"))

    elapsed = time.perf_counter() - started
    print(
        "MF_FRAMED_WORKER_RESULT",
        worker_id,
        "TASKS",
        completed,
        "FP4_NODES",
        completed * expected_nodes,
        "PEER_TASKS_SENT",
        len(pending),
        "PEER_TASKS_COMPUTED",
        len(served),
        "PEER_RESULTS_VALIDATED",
        len(responses),
        "SECONDS",
        round(elapsed, 3),
        flush=True,
    )
    if completed != rounds or len(responses) != 3 or len(served) != 3:
        raise RuntimeError("worker did not complete all assigned work")
    print("MF_FRAMED_WORKER_PASS", worker_id, flush=True)


def main() -> None:
    worker_id = int(os.environ["WORKER_ID"])
    host = os.environ["MF_TCP_HOST"]
    port = int(os.environ["MF_TCP_PORT"])
    run_worker(worker_id, host, port)


if __name__ == "__main__":
    main()

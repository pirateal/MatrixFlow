#!/usr/bin/env python3
"""MatrixFlow framed FP4 worker, peer RPC client, and lease-queue worker."""

from __future__ import annotations

import hashlib
import os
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
    TASK_REQUEST,
    Frame,
    pack_fp4,
    recv_frame,
    send_frame,
    send_frames,
    unpack_fp4,
)


def transform(values: list[int], worker: int, sequence: int) -> list[int]:
    return [(value * value + 3 * value + worker + sequence) & 15 for value in values]


def scheduler_transform(values: list[int], worker: int, task_id: int) -> list[int]:
    return [(value * value + 3 * value + worker + task_id) & 15 for value in values]


def run_worker(worker_id: int, host: str, port: int) -> None:
    rounds = 8
    expected_nodes = 8192
    peer_nodes = 1024
    scheduler_nodes = 1024
    peer_targets = [dest for dest in range(1, 5) if dest != worker_id]
    pending: dict[int, tuple[int, int, list[int]]] = {}
    completed = 0
    peer_results: set[int] = set()
    peer_served: set[int] = set()
    scheduler_completed: set[int] = set()
    adaptive_completed: set[int] = set()
    adaptive_nodes_completed = 0
    started = time.perf_counter()

    with socket.create_connection((host, port), timeout=90) as sock:
        sock.settimeout(120)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        send_frame(sock, Frame(HELLO, worker_id, 0, bytes([worker_id])))

        # Stage 1: alternating sequential baseline and pipelined batch on this same TCP session.
        mode_order = ("sequential", "batched") if worker_id % 2 else ("batched", "sequential")
        for mode in mode_order:
            mode_id = 1 if mode == "sequential" else 2
            mode_started = time.perf_counter()

            if mode == "sequential":
                # Reference path: one task/result/ack exchange at a time.
                for sequence in range(rounds):
                    task = recv_frame(sock)
                    if task.frame_type != TASK or task.peer_id != worker_id or task.sequence != sequence:
                        raise RuntimeError("invalid sequential core task frame")
                    if len(task.payload) < 8:
                        raise RuntimeError("short sequential core task payload")
                    task_id, count = struct.unpack("!II", task.payload[:8])
                    expected_id = (worker_id << 16) | (mode_id << 8) | sequence
                    if task_id != expected_id or count != expected_nodes:
                        raise RuntimeError("sequential core task metadata mismatch")

                    values = unpack_fp4(task.payload[8:], count)
                    packed_result = pack_fp4(transform(values, worker_id, sequence))
                    send_frame(
                        sock,
                        Frame(HEARTBEAT, worker_id, sequence, struct.pack("!I", task_id)),
                    )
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
                        raise RuntimeError("sequential core ACK verification failed")
                    completed += 1

            else:
                # Pipeline path: accept the complete task window, then send all results in one batch.
                core_responses: list[Frame] = []
                expected_core_acks: dict[int, tuple[int, bytes]] = {}
                for sequence in range(rounds):
                    task = recv_frame(sock)
                    if task.frame_type != TASK or task.peer_id != worker_id or task.sequence != sequence:
                        raise RuntimeError("invalid batched core task frame")
                    if len(task.payload) < 8:
                        raise RuntimeError("short batched core task payload")
                    task_id, count = struct.unpack("!II", task.payload[:8])
                    expected_id = (worker_id << 16) | (mode_id << 8) | sequence
                    if task_id != expected_id or count != expected_nodes:
                        raise RuntimeError("batched core task metadata mismatch")

                    values = unpack_fp4(task.payload[8:], count)
                    packed_result = pack_fp4(transform(values, worker_id, sequence))
                    core_responses.append(
                        Frame(HEARTBEAT, worker_id, sequence, struct.pack("!I", task_id))
                    )
                    result_body = struct.pack("!II", task_id, count) + packed_result
                    core_responses.append(Frame(RESULT, worker_id, sequence, result_body))
                    expected_core_acks[sequence] = (task_id, packed_result)

                send_frames(sock, core_responses)
                for sequence in range(rounds):
                    task_id, packed_result = expected_core_acks[sequence]
                    ack = recv_frame(sock)
                    expected_ack = struct.pack("!I", task_id) + hashlib.sha256(packed_result).digest()
                    if (
                        ack.frame_type != ACK
                        or ack.peer_id != worker_id
                        or ack.sequence != sequence
                        or ack.payload != expected_ack
                    ):
                        raise RuntimeError("batched core ACK verification failed")
                    completed += 1

            print(
                "MF_WORKER_CORE_MODE_TIMING",
                worker_id,
                mode,
                "TASKS",
                rounds,
                "SECONDS",
                round(time.perf_counter() - mode_started, 6),
                flush=True,
            )

        send_frame(sock, Frame(DONE, worker_id, rounds, b"core-complete"))
        ready = recv_frame(sock)
        if ready.frame_type != DONE or ready.peer_id != worker_id or ready.payload != b"peer-stage-ready":
            raise RuntimeError("peer-stage readiness marker mismatch")

        # Stage 2: submit one FP4 task to every other peer.
        for sequence, destination in enumerate(peer_targets):
            values = [
                (index * 11 + worker_id * 3 + destination * 5) & 15
                for index in range(peer_nodes)
            ]
            task_id = (worker_id << 24) | (destination << 16) | sequence
            body = struct.pack("!II", task_id, peer_nodes) + pack_fp4(values)
            send_frame(sock, Frame(PEER_DATA, worker_id, sequence, bytes([destination]) + body))
            pending[destination] = (sequence, task_id, values)

        while len(peer_results) < len(peer_targets) or len(peer_served) < len(peer_targets):
            frame = recv_frame(sock)
            if frame.frame_type == PEER_DATA:
                source = frame.peer_id
                if source not in range(1, 5) or source == worker_id or source in peer_served or len(frame.payload) < 8:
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
                peer_served.add(source)
                print("MF_PEER_TASK_COMPUTED", worker_id, source, sequence, flush=True)

            elif frame.frame_type == PEER_ACK:
                destination = frame.peer_id
                if destination not in pending or destination in peer_results:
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
                peer_results.add(destination)
                print("MF_PEER_RESULT_VALIDATED", worker_id, destination, sequence, flush=True)

            else:
                raise RuntimeError("unexpected frame type in peer stage: %s" % frame.frame_type)

        send_frame(sock, Frame(DONE, worker_id, rounds + len(peer_targets), b"peer-stage-complete"))

        # Stage 3: fixed recovery queue followed by measured-rate adaptive work.
        request_sequence = 0
        adaptive_mode = False
        while True:
            request_payload = b"adaptive-work" if adaptive_mode else b"need-work"
            send_frame(sock, Frame(TASK_REQUEST, worker_id, request_sequence, request_payload))
            request_sequence += 1
            response = recv_frame(sock)

            if response.frame_type == HEARTBEAT and response.payload == b"WAIT":
                time.sleep(0.05)
                continue

            if response.frame_type == DONE:
                if response.payload != b"scheduler-complete":
                    raise RuntimeError("invalid scheduler completion marker")
                break

            if response.frame_type != TASK or response.peer_id != worker_id or len(response.payload) < 8:
                raise RuntimeError("invalid scheduler task frame")

            task_id, count = struct.unpack("!II", response.payload[:8])
            if response.sequence != task_id:
                raise RuntimeError("scheduler task sequence mismatch")

            if response.flags == 1:
                # Calibration work: time only the FP4 transform, excluding network overhead.
                if adaptive_mode or task_id != 12000 + worker_id or count != 131072:
                    raise RuntimeError("invalid adaptive calibration task")
                values = unpack_fp4(response.payload[8:], count)
                compute_start = time.perf_counter()
                calibrated_values = scheduler_transform(values, worker_id, task_id)
                compute_seconds = max(time.perf_counter() - compute_start, 1e-9)
                packed_result = pack_fp4(calibrated_values)

                heartbeat_payload = struct.pack("!II", task_id, count)
                send_frame(sock, Frame(HEARTBEAT, worker_id, task_id, heartbeat_payload))
                result_body = struct.pack("!IId", task_id, count, compute_seconds) + packed_result
                send_frame(sock, Frame(RESULT, worker_id, task_id, result_body))

                ack = recv_frame(sock)
                expected_ack = struct.pack("!I", task_id) + hashlib.sha256(packed_result).digest()
                if (
                    ack.frame_type != ACK
                    or ack.peer_id != worker_id
                    or ack.sequence != task_id
                    or ack.payload != expected_ack
                ):
                    raise RuntimeError("adaptive calibration acknowledgement failed")
                adaptive_mode = True
                print(
                    "MF_ADAPTIVE_CALIBRATION_RESULT",
                    worker_id,
                    "NODES",
                    count,
                    "COMPUTE_SECONDS",
                    round(compute_seconds, 6),
                    flush=True,
                )
                continue

            if response.flags == 2:
                if not adaptive_mode or count < 1 or count > 32768:
                    raise RuntimeError("invalid adaptive tile task")
                values = unpack_fp4(response.payload[8:], count)
                packed_result = pack_fp4(scheduler_transform(values, worker_id, task_id))
                heartbeat_payload = struct.pack("!II", task_id, count)
                send_frame(sock, Frame(HEARTBEAT, worker_id, task_id, heartbeat_payload))
                result_body = struct.pack("!II", task_id, count) + packed_result
                send_frame(sock, Frame(RESULT, worker_id, task_id, result_body))

                ack = recv_frame(sock)
                expected_ack = struct.pack("!I", task_id) + hashlib.sha256(packed_result).digest()
                if (
                    ack.frame_type != ACK
                    or ack.peer_id != worker_id
                    or ack.sequence != task_id
                    or ack.payload != expected_ack
                ):
                    raise RuntimeError("adaptive tile acknowledgement failed")
                adaptive_completed.add(task_id)
                adaptive_nodes_completed += count
                print("MF_ADAPTIVE_WORKER_TILE", worker_id, task_id, count, flush=True)
                continue

            if response.flags != 0 or count != scheduler_nodes:
                raise RuntimeError("invalid fixed scheduler task metadata")

            # Worker 4 deliberately drops its first lease after receiving task 9000.
            # The coordinator must detect EOF and return that task to the shared queue.
            if worker_id == 4 and task_id == 9000:
                print("MF_SCHEDULER_INTENTIONAL_DROP", worker_id, task_id, flush=True)
                print("MF_SCHEDULER_DROP_TEST_PASS", worker_id, flush=True)
                return

            values = unpack_fp4(response.payload[8:], count)
            packed_result = pack_fp4(scheduler_transform(values, worker_id, task_id))
            heartbeat_payload = struct.pack("!II", task_id, count)
            send_frame(sock, Frame(HEARTBEAT, worker_id, task_id, heartbeat_payload))
            result_body = struct.pack("!II", task_id, count) + packed_result
            send_frame(sock, Frame(RESULT, worker_id, task_id, result_body))

            ack = recv_frame(sock)
            expected_ack = struct.pack("!I", task_id) + hashlib.sha256(packed_result).digest()
            if (
                ack.frame_type != ACK
                or ack.peer_id != worker_id
                or ack.sequence != task_id
                or ack.payload != expected_ack
            ):
                raise RuntimeError("scheduler result acknowledgement failed")
            scheduler_completed.add(task_id)
            print("MF_SCHEDULER_TASK_COMPLETE", worker_id, task_id, flush=True)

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
        len(peer_served),
        "PEER_RESULTS_VALIDATED",
        len(peer_results),
        "SCHEDULER_TASKS",
        len(scheduler_completed),
        "ADAPTIVE_TASKS",
        len(adaptive_completed),
        "ADAPTIVE_NODES",
        adaptive_nodes_completed,
        "SECONDS",
        round(elapsed, 3),
        flush=True,
    )
    if completed != rounds * 2 or len(peer_results) != 3 or len(peer_served) != 3:
        raise RuntimeError("worker did not complete all assigned work")
    if worker_id == 4:
        raise RuntimeError("worker 4 should have performed the deliberate lease drop")
    if worker_id in (1, 2, 3) and not adaptive_completed:
        raise RuntimeError("active worker did not receive any adaptive tiles")
    print("MF_FRAMED_WORKER_PASS", worker_id, flush=True)


def main() -> None:
    worker_id = int(os.environ["WORKER_ID"])
    host = os.environ["MF_TCP_HOST"]
    port = int(os.environ["MF_TCP_PORT"])
    run_worker(worker_id, host, port)


if __name__ == "__main__":
    main()

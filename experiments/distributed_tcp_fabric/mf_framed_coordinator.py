#!/usr/bin/env python3
"""MatrixFlow framed TCP hub with all-to-all peer compute and leased task recovery."""

from __future__ import annotations

import hashlib
import os
import socket
import struct
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))

from mf_tcp_protocol import (  # noqa: E402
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

WORKERS = 4
ROUNDS = 8
NODES = 8192
PEER_NODES = 1024
SCHEDULER_NODES = 1024
SCHEDULER_NORMAL_IDS = tuple(range(1000, 1008))
SCHEDULER_DROP_ID = 9000
SCHEDULER_ALL_IDS = set(SCHEDULER_NORMAL_IDS) | {SCHEDULER_DROP_ID}

ACTIVE_WORKERS = {1, 2, 3}
CALIBRATION_FLAG = 1
ADAPTIVE_TASK_FLAG = 2
CALIBRATION_NODES = 131072
ADAPTIVE_TOTAL_NODES = 196608
ADAPTIVE_MIN_TILE = 4096
ADAPTIVE_MAX_TILE = 32768
ADAPTIVE_TILE_UNIT = 4096
ADAPTIVE_TARGET_SECONDS = 0.001
CALIBRATION_TASK_BASE = 12000
ADAPTIVE_TASK_BASE = 13000

ready: set[int] = set()
core_done: set[int] = set()
peer_done: set[int] = set()
scheduler_done: set[int] = set()
lost_workers: set[int] = set()
worker_sockets: dict[int, socket.socket] = {}
send_locks = {worker_id: threading.Lock() for worker_id in range(1, WORKERS + 1)}
errors: list[tuple[int | None, str]] = []

totals = {
    "tasks": 0,
    "nodes": 0,
    "heartbeats": 0,
    "core_batches": 0,
    "peer_tasks": 0,
    "peer_nodes": 0,
    "peer_acks": 0,
    "scheduler_tasks": 0,
    "scheduler_nodes": 0,
    "adaptive_tasks": 0,
    "adaptive_nodes": 0,
}
state_lock = threading.Lock()
all_core_done = threading.Event()
all_peer_ready_sent = threading.Event()
all_peer_done = threading.Event()
all_done = threading.Event()

ready_frames_sent = 0
routed_requests: set[tuple[int, int, int]] = set()
routed_acks: set[tuple[int, int, int]] = set()

scheduler_specs: dict[int, dict[str, object]] = {}
for scheduler_task_id in (*SCHEDULER_NORMAL_IDS, SCHEDULER_DROP_ID):
    scheduler_specs[scheduler_task_id] = {
        "task_id": scheduler_task_id,
        "count": SCHEDULER_NODES,
        "values": [
            (index * 9 + scheduler_task_id * 7) & 15
            for index in range(SCHEDULER_NODES)
        ],
    }
scheduler_queue = deque(scheduler_specs[task_id] for task_id in SCHEDULER_NORMAL_IDS)
inflight: dict[int, dict[str, object]] = {}
task_attempts = {task_id: 0 for task_id in SCHEDULER_ALL_IDS}
scheduler_completed: set[int] = set()
scheduler_reassignments = 0
forced_drop_assigned = False

calibration_rates: dict[int, float] = {}
adaptive_tile_sizes: dict[int, int] = {}
adaptive_budget_by_worker: dict[int, int] = {}
adaptive_ready = threading.Event()
adaptive_remaining = ADAPTIVE_TOTAL_NODES
adaptive_next_task_id = ADAPTIVE_TASK_BASE
adaptive_inflight: dict[int, dict[str, object]] = {}
adaptive_completed_ids: set[int] = set()
adaptive_tasks_by_worker = {worker_id: 0 for worker_id in ACTIVE_WORKERS}
adaptive_nodes_by_worker = {worker_id: 0 for worker_id in ACTIVE_WORKERS}
core_mode_timings: dict[int, dict[str, float]] = {}


def log(*parts: object) -> None:
    print(*parts, flush=True)


def transform(values: list[int], worker_id: int, sequence: int) -> list[int]:
    return [(value * value + 3 * value + worker_id + sequence) & 15 for value in values]



def make_core_task(worker_id: int, sequence: int, mode_id: int) -> tuple[Frame, list[int], int]:
    values = [
        (index * 7 + worker_id * 3 + sequence * 5) & 15
        for index in range(NODES)
    ]
    task_id = (worker_id << 16) | (mode_id << 8) | sequence
    payload = struct.pack("!II", task_id, NODES) + pack_fp4(values)
    return Frame(TASK, worker_id, sequence, payload), values, task_id


def verify_core_result(
    conn: socket.socket,
    worker_id: int,
    sequence: int,
    task_id: int,
    values: list[int],
) -> Frame:
    heartbeat = recv_frame(conn)
    if (
        heartbeat.frame_type != HEARTBEAT
        or heartbeat.peer_id != worker_id
        or heartbeat.sequence != sequence
        or heartbeat.payload != struct.pack("!I", task_id)
    ):
        raise ValueError("core heartbeat mismatch")

    result = recv_frame(conn)
    if (
        result.frame_type != RESULT
        or result.peer_id != worker_id
        or result.sequence != sequence
        or len(result.payload) < 8
    ):
        raise ValueError("core result frame header mismatch")
    received_id, count = struct.unpack("!II", result.payload[:8])
    if received_id != task_id or count != NODES:
        raise ValueError("core task identity/count mismatch")
    packed_result = result.payload[8:]
    actual = unpack_fp4(packed_result, count)
    if actual != transform(values, worker_id, sequence):
        raise ValueError("core FP4 result mismatch")

    digest = hashlib.sha256(packed_result).digest()
    return Frame(ACK, worker_id, sequence, struct.pack("!I", task_id) + digest)


def scheduler_transform(values: list[int], worker_id: int, task_id: int) -> list[int]:
    return [
        (value * value + 3 * value + worker_id + task_id) & 15
        for value in values
    ]


def adaptive_tile_size(rate_nodes_per_second: float) -> int:
    """Choose a bounded FP4 tile targeting a short, worker-specific compute interval."""
    raw_nodes = rate_nodes_per_second * ADAPTIVE_TARGET_SECONDS
    rounded = int(round(raw_nodes / ADAPTIVE_TILE_UNIT)) * ADAPTIVE_TILE_UNIT
    return max(ADAPTIVE_MIN_TILE, min(ADAPTIVE_MAX_TILE, rounded))


def adaptive_work_budgets(rates: dict[int, float]) -> dict[int, int]:
    """Split the total FP4 node budget by measured worker rate using largest remainders."""
    if set(rates) != ACTIVE_WORKERS or any(rate <= 0.0 for rate in rates.values()):
        raise ValueError("adaptive work budgets require one positive rate per active worker")

    total_units = ADAPTIVE_TOTAL_NODES // ADAPTIVE_TILE_UNIT
    total_rate = sum(rates.values())
    exact_units = {
        worker_id: total_units * rates[worker_id] / total_rate
        for worker_id in ACTIVE_WORKERS
    }
    assigned_units = {
        worker_id: max(1, int(exact_units[worker_id]))
        for worker_id in ACTIVE_WORKERS
    }
    remaining_units = total_units - sum(assigned_units.values())

    order = sorted(
        ACTIVE_WORKERS,
        key=lambda worker_id: (exact_units[worker_id] - int(exact_units[worker_id]), -worker_id),
        reverse=True,
    )
    for worker_id in order[:remaining_units]:
        assigned_units[worker_id] += 1

    if sum(assigned_units.values()) != total_units:
        raise RuntimeError("adaptive work budget rounding did not conserve all FP4 nodes")
    return {
        worker_id: assigned_units[worker_id] * ADAPTIVE_TILE_UNIT
        for worker_id in ACTIVE_WORKERS
    }


def adaptive_input_values(task_id: int, count: int) -> list[int]:
    return [(index * 13 + task_id * 3 + 7) & 15 for index in range(count)]


def adaptive_transform(values: list[int], worker_id: int, task_id: int) -> list[int]:
    return [(value * value + 3 * value + worker_id + task_id) & 15 for value in values]


def send_to(worker_id: int, frame: Frame) -> None:
    target = worker_sockets.get(worker_id)
    if target is None:
        raise RuntimeError("destination worker is not connected: %s" % worker_id)
    with send_locks[worker_id]:
        send_frame(target, frame)


def task_payload(task: dict[str, object]) -> bytes:
    task_id = int(task["task_id"])
    count = int(task["count"])
    values = task["values"]
    assert isinstance(values, list)
    return struct.pack("!II", task_id, count) + pack_fp4(values)


def select_scheduler_work(worker_id: int) -> tuple[str, dict[str, object] | None]:
    """Atomically lease a task, wait, or finish an idle worker."""
    global forced_drop_assigned

    with state_lock:
        if worker_id == 4 and not forced_drop_assigned:
            forced_drop_assigned = True
            task = scheduler_specs[SCHEDULER_DROP_ID]
        elif scheduler_queue:
            task = scheduler_queue.popleft()
        else:
            all_tasks_finished = (
                forced_drop_assigned
                and scheduler_completed == SCHEDULER_ALL_IDS
                and not scheduler_queue
                and not inflight
                and lost_workers == {4}
            )
            if all_tasks_finished:
                return "adaptive", None
            return "wait", None

        if worker_id in inflight:
            raise RuntimeError("worker requested another task while holding a lease")
        inflight[worker_id] = task
        task_id = int(task["task_id"])
        task_attempts[task_id] += 1
        log("MF_SCHEDULER_LEASED", worker_id, task_id, "ATTEMPT", task_attempts[task_id])
        return "task", task


def handle_adaptive_scheduler(conn: socket.socket, worker_id: int) -> None:
    """Calibrate a worker, then distribute tiles sized from its measured FP4 rate."""
    global adaptive_remaining, adaptive_next_task_id

    calibration_task_id = CALIBRATION_TASK_BASE + worker_id
    calibration_values = [
        (index * 5 + worker_id * 9) & 15
        for index in range(CALIBRATION_NODES)
    ]
    calibration_payload = (
        struct.pack("!II", calibration_task_id, CALIBRATION_NODES)
        + pack_fp4(calibration_values)
    )
    send_to(
        worker_id,
        Frame(TASK, worker_id, calibration_task_id, calibration_payload, flags=CALIBRATION_FLAG),
    )

    heartbeat = recv_frame(conn)
    expected_heartbeat = struct.pack("!II", calibration_task_id, CALIBRATION_NODES)
    if (
        heartbeat.frame_type != HEARTBEAT
        or heartbeat.peer_id != worker_id
        or heartbeat.sequence != calibration_task_id
        or heartbeat.payload != expected_heartbeat
    ):
        raise ValueError("adaptive calibration heartbeat mismatch")

    result = recv_frame(conn)
    header_size = struct.calcsize("!IId")
    if (
        result.frame_type != RESULT
        or result.peer_id != worker_id
        or result.sequence != calibration_task_id
        or len(result.payload) < header_size
    ):
        raise ValueError("adaptive calibration result header mismatch")
    received_id, count, compute_seconds = struct.unpack("!IId", result.payload[:header_size])
    if received_id != calibration_task_id or count != CALIBRATION_NODES:
        raise ValueError("adaptive calibration task identity/count mismatch")
    if not (compute_seconds > 0.0 and compute_seconds < 60.0):
        raise ValueError("adaptive calibration time is invalid")

    packed_result = result.payload[header_size:]
    actual = unpack_fp4(packed_result, count)
    if actual != adaptive_transform(calibration_values, worker_id, calibration_task_id):
        raise ValueError("adaptive calibration FP4 result mismatch")

    digest = hashlib.sha256(packed_result).digest()
    send_to(
        worker_id,
        Frame(ACK, worker_id, calibration_task_id, struct.pack("!I", calibration_task_id) + digest),
    )

    measured_rate = count / compute_seconds
    with state_lock:
        calibration_rates[worker_id] = measured_rate
        if set(calibration_rates) == ACTIVE_WORKERS:
            for active_id, rate in calibration_rates.items():
                adaptive_tile_sizes[active_id] = adaptive_tile_size(rate)
            adaptive_budget_by_worker.update(adaptive_work_budgets(calibration_rates))
            adaptive_ready.set()

    log(
        "MF_ADAPTIVE_CALIBRATION",
        worker_id,
        "NODES_PER_SECOND",
        round(measured_rate, 2),
    )

    if not adaptive_ready.wait(90):
        raise TimeoutError("adaptive calibration barrier timed out")
    chosen_tile = adaptive_tile_sizes[worker_id]
    log("MF_ADAPTIVE_TILE_ASSIGNED", worker_id, chosen_tile)

    while True:
        request = recv_frame(conn)
        if (
            request.frame_type != TASK_REQUEST
            or request.peer_id != worker_id
            or request.payload != b"adaptive-work"
        ):
            raise ValueError("invalid adaptive work request")

        task: dict[str, object] | None = None
        action = "wait"
        with state_lock:
            if worker_id in adaptive_inflight:
                raise RuntimeError("worker requested new adaptive work while holding a lease")

            worker_budget_remaining = (
                adaptive_budget_by_worker[worker_id] - adaptive_nodes_by_worker[worker_id]
            )
            if worker_budget_remaining > 0 and adaptive_remaining > 0:
                count = min(chosen_tile, worker_budget_remaining, adaptive_remaining)
                task_id = adaptive_next_task_id
                adaptive_next_task_id += 1
                adaptive_remaining -= count
                task = {
                    "task_id": task_id,
                    "count": count,
                    "values": adaptive_input_values(task_id, count),
                }
                adaptive_inflight[worker_id] = task
                action = "task"
                log("MF_ADAPTIVE_LEASED", worker_id, task_id, count)

            elif worker_budget_remaining == 0 and worker_id not in adaptive_inflight:
                action = "done"
            elif adaptive_remaining == 0:
                raise RuntimeError("global adaptive queue exhausted before worker budget")

        if action == "wait":
            send_to(worker_id, Frame(HEARTBEAT, worker_id, request.sequence, b"WAIT"))
            continue

        if action == "done":
            send_to(worker_id, Frame(DONE, worker_id, request.sequence, b"scheduler-complete"))
            with state_lock:
                scheduler_done.add(worker_id)
                log("MF_ADAPTIVE_WORKER_DONE", worker_id)
                if scheduler_done == ACTIVE_WORKERS:
                    all_done.set()
            break

        assert task is not None
        task_id = int(task["task_id"])
        count = int(task["count"])
        values = task["values"]
        assert isinstance(values, list)
        send_to(
            worker_id,
            Frame(TASK, worker_id, task_id, task_payload(task), flags=ADAPTIVE_TASK_FLAG),
        )

        heartbeat = recv_frame(conn)
        expected_heartbeat = struct.pack("!II", task_id, count)
        if (
            heartbeat.frame_type != HEARTBEAT
            or heartbeat.peer_id != worker_id
            or heartbeat.sequence != task_id
            or heartbeat.payload != expected_heartbeat
        ):
            raise ValueError("adaptive task heartbeat mismatch")

        result = recv_frame(conn)
        if (
            result.frame_type != RESULT
            or result.peer_id != worker_id
            or result.sequence != task_id
            or len(result.payload) < 8
        ):
            raise ValueError("adaptive task result header mismatch")
        received_id, received_count = struct.unpack("!II", result.payload[:8])
        if received_id != task_id or received_count != count:
            raise ValueError("adaptive task result identity/count mismatch")
        packed_result = result.payload[8:]
        actual = unpack_fp4(packed_result, count)
        if actual != adaptive_transform(values, worker_id, task_id):
            raise ValueError("adaptive task FP4 result mismatch")

        digest = hashlib.sha256(packed_result).digest()
        send_to(
            worker_id,
            Frame(ACK, worker_id, task_id, struct.pack("!I", task_id) + digest),
        )

        with state_lock:
            held = adaptive_inflight.pop(worker_id, None)
            if held is not task:
                raise RuntimeError("adaptive task lease changed before completion")
            if task_id in adaptive_completed_ids:
                raise RuntimeError("adaptive task was completed twice")
            adaptive_completed_ids.add(task_id)
            totals["adaptive_tasks"] += 1
            totals["adaptive_nodes"] += count
            adaptive_tasks_by_worker[worker_id] += 1
            adaptive_nodes_by_worker[worker_id] += count

        log("MF_ADAPTIVE_TASK_COMPLETE", worker_id, task_id, count)


def handle_scheduler(conn: socket.socket, worker_id: int) -> None:
    """Serve fixed recovery tasks, then calibrate and serve adaptive FP4 tiles."""
    global scheduler_reassignments

    while True:
        request = recv_frame(conn)
        if (
            request.frame_type != TASK_REQUEST
            or request.peer_id != worker_id
            or request.payload != b"need-work"
        ):
            raise ValueError("invalid scheduler task request")

        action, task = select_scheduler_work(worker_id)
        if action == "wait":
            send_to(worker_id, Frame(HEARTBEAT, worker_id, request.sequence, b"WAIT"))
            continue

        if action == "adaptive":
            if worker_id not in ACTIVE_WORKERS:
                raise ValueError("lost worker cannot enter adaptive scheduler")
            handle_adaptive_scheduler(conn, worker_id)
            break

        assert action == "task" and task is not None
        task_id = int(task["task_id"])
        count = int(task["count"])
        values = task["values"]
        assert isinstance(values, list)
        send_to(worker_id, Frame(TASK, worker_id, task_id, task_payload(task)))

        # Worker 4 intentionally closes its connection after receiving lease 9000.
        try:
            heartbeat = recv_frame(conn)
        except (EOFError, OSError) as exc:
            expected_drop = False
            with state_lock:
                held = inflight.get(worker_id)
                if (
                    worker_id == 4
                    and task_id == SCHEDULER_DROP_ID
                    and held is task
                    and task_id not in scheduler_completed
                ):
                    inflight.pop(worker_id, None)
                    scheduler_queue.appendleft(task)
                    lost_workers.add(worker_id)
                    scheduler_reassignments += 1
                    expected_drop = True
            if expected_drop:
                log("MF_SCHEDULER_WORKER_LOST", worker_id, "TASK", task_id, "REASON", type(exc).__name__)
                log("MF_SCHEDULER_TASK_REQUEUED", task_id)
                log("MF_SCHEDULER_REASSIGNMENT_REQUIRED", task_id)
                break
            raise

        expected_heartbeat = struct.pack("!II", task_id, count)
        if (
            heartbeat.frame_type != HEARTBEAT
            or heartbeat.peer_id != worker_id
            or heartbeat.sequence != task_id
            or heartbeat.payload != expected_heartbeat
        ):
            raise ValueError("scheduler task heartbeat mismatch")

        result = recv_frame(conn)
        if (
            result.frame_type != RESULT
            or result.peer_id != worker_id
            or result.sequence != task_id
            or len(result.payload) < 8
        ):
            raise ValueError("scheduler result frame header mismatch")

        received_id, received_count = struct.unpack("!II", result.payload[:8])
        if received_id != task_id or received_count != count:
            raise ValueError("scheduler result task identity/count mismatch")
        packed_result = result.payload[8:]
        actual = unpack_fp4(packed_result, count)
        expected = scheduler_transform(values, worker_id, task_id)
        if actual != expected:
            raise ValueError("scheduler FP4 result mismatch")

        digest = hashlib.sha256(packed_result).digest()
        send_to(worker_id, Frame(ACK, worker_id, task_id, struct.pack("!I", task_id) + digest))

        with state_lock:
            held = inflight.pop(worker_id, None)
            if held is not task:
                raise RuntimeError("scheduler lease changed before completion")
            if task_id in scheduler_completed:
                raise RuntimeError("scheduler task was completed twice")
            scheduler_completed.add(task_id)
            totals["scheduler_tasks"] += 1
            totals["scheduler_nodes"] += count
        log("MF_SCHEDULER_TASK_COMPLETE", worker_id, task_id)


def handle(conn: socket.socket) -> None:
    global ready_frames_sent
    worker_id: int | None = None

    try:
        conn.settimeout(120)
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        hello = recv_frame(conn)
        if hello.frame_type != HELLO or len(hello.payload) != 1:
            raise ValueError("invalid HELLO")
        worker_id = hello.payload[0]
        if hello.peer_id != worker_id or not 1 <= worker_id <= WORKERS:
            raise ValueError("worker identity mismatch")

        with state_lock:
            if worker_id in ready:
                raise ValueError("duplicate worker")
            ready.add(worker_id)
            worker_sockets[worker_id] = conn
        log("MF_FRAMED_CONNECTED", worker_id)

        # Stage 1: compare sequential RPCs with an eight-task pipelined window.
        worker_timings: dict[str, float] = {}
        mode_order = ("sequential", "batched") if worker_id % 2 else ("batched", "sequential")

        for mode in mode_order:
            mode_id = 1 if mode == "sequential" else 2
            mode_started = time.perf_counter()

            if mode == "sequential":
                # Reference path: complete one request/result/ack round trip per task.
                for sequence in range(ROUNDS):
                    task_frame, values, task_id = make_core_task(worker_id, sequence, mode_id)
                    send_to(worker_id, task_frame)
                    ack = verify_core_result(conn, worker_id, sequence, task_id, values)
                    send_to(worker_id, ack)
                    with state_lock:
                        totals["tasks"] += 1
                        totals["nodes"] += NODES
                        totals["heartbeats"] += 1
                    log("MF_FRAMED_TASK_OK", worker_id, mode, sequence)

            else:
                # Pipeline path: lease all eight tasks, then return all results and ACKs in batches.
                core_tasks: dict[int, tuple[int, list[int]]] = {}
                task_frames: list[Frame] = []
                for sequence in range(ROUNDS):
                    task_frame, values, task_id = make_core_task(worker_id, sequence, mode_id)
                    core_tasks[sequence] = (task_id, values)
                    task_frames.append(task_frame)

                with send_locks[worker_id]:
                    send_frames(conn, task_frames)
                with state_lock:
                    totals["core_batches"] += 1
                log("MF_FRAMED_CORE_BATCH_SENT", worker_id, "TASKS", len(task_frames))

                ack_frames: list[Frame] = []
                for sequence in range(ROUNDS):
                    task_id, values = core_tasks[sequence]
                    ack_frames.append(
                        verify_core_result(conn, worker_id, sequence, task_id, values)
                    )
                    with state_lock:
                        totals["tasks"] += 1
                        totals["nodes"] += NODES
                        totals["heartbeats"] += 1

                with send_locks[worker_id]:
                    send_frames(conn, ack_frames)
                log("MF_FRAMED_CORE_BATCH_ACKED", worker_id, "TASKS", len(ack_frames))

            elapsed = time.perf_counter() - mode_started
            worker_timings[mode] = elapsed
            log(
                "MF_FRAMED_CORE_MODE_TIMING",
                worker_id,
                mode,
                "TASKS",
                ROUNDS,
                "SECONDS",
                round(elapsed, 6),
            )

        with state_lock:
            core_mode_timings[worker_id] = worker_timings

        core_marker = recv_frame(conn)
        if (
            core_marker.frame_type != DONE
            or core_marker.peer_id != worker_id
            or core_marker.payload != b"core-complete"
        ):
            raise ValueError("core completion marker mismatch")

        with state_lock:
            core_done.add(worker_id)
            if len(core_done) == WORKERS:
                all_core_done.set()
        if not all_core_done.wait(120):
            raise TimeoutError("not all workers reached peer stage")

        send_to(worker_id, Frame(DONE, worker_id, ROUNDS, b"peer-stage-ready"))
        with state_lock:
            ready_frames_sent += 1
            if ready_frames_sent == WORKERS:
                all_peer_ready_sent.set()
        if not all_peer_ready_sent.wait(60):
            raise TimeoutError("peer stage readiness barrier timed out")

        # Stage 2: the hub routes peer-originated FP4 tasks and peer results.
        while True:
            frame = recv_frame(conn)
            if frame.peer_id != worker_id:
                raise ValueError("peer frame origin/header mismatch")

            if frame.frame_type == PEER_DATA:
                if not frame.payload:
                    raise ValueError("empty peer request")
                destination = frame.payload[0]
                body = frame.payload[1:]
                if not 1 <= destination <= WORKERS or destination == worker_id or len(body) < 8:
                    raise ValueError("invalid peer request destination or body")
                task_id, count = struct.unpack("!II", body[:8])
                if count != PEER_NODES or task_id != ((worker_id << 24) | (destination << 16) | frame.sequence):
                    raise ValueError("peer request task metadata mismatch")
                if len(body) != 8 + (count + 1) // 2:
                    raise ValueError("peer request payload length mismatch")
                key = (worker_id, destination, frame.sequence)
                with state_lock:
                    if key in routed_requests:
                        raise ValueError("duplicate peer request")
                    routed_requests.add(key)
                    totals["peer_tasks"] += 1
                    totals["peer_nodes"] += count
                send_to(destination, Frame(PEER_DATA, worker_id, frame.sequence, body))
                log("MF_PEER_REQUEST_ROUTED", worker_id, destination, frame.sequence)

            elif frame.frame_type == PEER_ACK:
                if not frame.payload:
                    raise ValueError("empty peer result")
                origin = frame.payload[0]
                body = frame.payload[1:]
                if not 1 <= origin <= WORKERS or origin == worker_id or len(body) < 40:
                    raise ValueError("invalid peer result origin or body")
                task_id, count = struct.unpack("!II", body[:8])
                if count != PEER_NODES or task_id != ((origin << 24) | (worker_id << 16) | frame.sequence):
                    raise ValueError("peer result task metadata mismatch")
                if len(body) != 8 + (count + 1) // 2 + 32:
                    raise ValueError("peer result payload length mismatch")
                key = (origin, worker_id, frame.sequence)
                with state_lock:
                    if key in routed_acks:
                        raise ValueError("duplicate peer result")
                    routed_acks.add(key)
                    totals["peer_acks"] += 1
                send_to(origin, Frame(PEER_ACK, worker_id, frame.sequence, body))
                log("MF_PEER_RESULT_ROUTED", worker_id, origin, frame.sequence)

            elif frame.frame_type == DONE:
                if frame.payload != b"peer-stage-complete":
                    raise ValueError("peer completion marker mismatch")
                with state_lock:
                    peer_done.add(worker_id)
                    log("MF_FRAMED_WORKER_DONE", worker_id)
                    if len(peer_done) == WORKERS:
                        all_peer_done.set()
                break

            else:
                raise ValueError("unexpected frame type in peer stage: %s" % frame.frame_type)

        if not all_peer_done.wait(120):
            raise TimeoutError("not all peers reached scheduler stage")

        # Stage 3: shared queue, heartbeats, leases, completion, and worker-loss recovery.
        handle_scheduler(conn, worker_id)

    except Exception as exc:
        with state_lock:
            errors.append((worker_id, repr(exc)))
            log("MF_FRAMED_ERROR", worker_id, repr(exc))
            all_core_done.set()
            all_peer_ready_sent.set()
            all_peer_done.set()
            all_done.set()
    finally:
        conn.close()


def main() -> int:
    server = socket.socket()
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind(("127.0.0.1", 8765))
    server.listen(WORKERS)
    server.settimeout(180)
    log("MF_FRAMED_COORDINATOR_READY")

    local_env = os.environ.copy()
    local_env.update(
        {
            "WORKER_ID": "1",
            "MF_TCP_HOST": "127.0.0.1",
            "MF_TCP_PORT": "8765",
        }
    )
    local_worker = subprocess.Popen(
        [sys.executable, str(HERE / "mf_framed_worker.py")],
        cwd=ROOT,
        env=local_env,
    )

    threads: list[threading.Thread] = []
    try:
        while len(threads) < WORKERS:
            connection, _ = server.accept()
            thread = threading.Thread(target=handle, args=(connection,), daemon=True)
            thread.start()
            threads.append(thread)

        if not all_done.wait(180):
            raise TimeoutError("scheduler completion timeout")
    finally:
        server.close()

    for thread in threads:
        thread.join(timeout=10)
    local_worker_rc = local_worker.wait(timeout=20)

    expected_peer_tasks = WORKERS * (WORKERS - 1)
    attempts_total = sum(task_attempts.values())
    lost_list = sorted(lost_workers)

    log(
        "MF_FRAMED_SUMMARY",
        "CONNECTED", len(ready),
        "CORE_WORKERS_DONE", len(core_done),
        "WORKERS_DONE", len(peer_done),
        "TASKS", totals["tasks"],
        "NODES", totals["nodes"],
        "HEARTBEATS", totals["heartbeats"],
        "CORE_BATCHES", totals["core_batches"],
        "CORE_MODE_TIMINGS", core_mode_timings,
        "PEER_TASKS", totals["peer_tasks"],
        "PEER_NODES", totals["peer_nodes"],
        "PEER_ACKS", totals["peer_acks"],
        "SCHED_TASKS", totals["scheduler_tasks"],
        "SCHED_NODES", totals["scheduler_nodes"],
        "SCHED_ATTEMPTS", attempts_total,
        "SCHED_REASSIGNMENTS", scheduler_reassignments,
        "LOST_WORKERS", len(lost_workers),
        "LOST_WORKER_IDS", lost_list,
        "SCHED_WORKERS_DONE", len(scheduler_done),
        "QUEUE_REMAINING", len(scheduler_queue),
        "INFLIGHT_REMAINING", len(inflight),
        "ERRORS", len(errors),
        "LOCAL_WORKER_RC", local_worker_rc,
        "CALIBRATION_RATES", {wid: round(rate, 2) for wid, rate in calibration_rates.items()},
        "ADAPTIVE_TILES", adaptive_tile_sizes,
        "ADAPTIVE_BUDGETS", adaptive_budget_by_worker,
        "ADAPTIVE_TASKS", totals["adaptive_tasks"],
        "ADAPTIVE_NODES", totals["adaptive_nodes"],
        "ADAPTIVE_PER_WORKER", {
            wid: {"tasks": adaptive_tasks_by_worker[wid], "nodes": adaptive_nodes_by_worker[wid]}
            for wid in sorted(ACTIVE_WORKERS)
        },
        "ADAPTIVE_REMAINING", adaptive_remaining,
        "ADAPTIVE_INFLIGHT", len(adaptive_inflight),
    )

    passed = (
        len(ready) == WORKERS
        and len(core_done) == WORKERS
        and len(peer_done) == WORKERS
        and totals["tasks"] == WORKERS * ROUNDS * 2
        and totals["nodes"] == WORKERS * ROUNDS * 2 * NODES
        and totals["heartbeats"] == WORKERS * ROUNDS * 2
        and totals["core_batches"] == WORKERS
        and set(core_mode_timings) == set(range(1, WORKERS + 1))
        and all(set(timings) == {"sequential", "batched"} for timings in core_mode_timings.values())
        and totals["peer_tasks"] == expected_peer_tasks
        and totals["peer_nodes"] == expected_peer_tasks * PEER_NODES
        and totals["peer_acks"] == expected_peer_tasks
        and len(routed_requests) == expected_peer_tasks
        and len(routed_acks) == expected_peer_tasks
        and scheduler_completed == SCHEDULER_ALL_IDS
        and totals["scheduler_tasks"] == len(SCHEDULER_ALL_IDS)
        and totals["scheduler_nodes"] == len(SCHEDULER_ALL_IDS) * SCHEDULER_NODES
        and attempts_total == len(SCHEDULER_NORMAL_IDS) + 2
        and task_attempts[SCHEDULER_DROP_ID] == 2
        and scheduler_reassignments == 1
        and lost_workers == {4}
        and scheduler_done == ACTIVE_WORKERS
        and not scheduler_queue
        and not inflight
        and set(calibration_rates) == ACTIVE_WORKERS
        and set(adaptive_tile_sizes) == ACTIVE_WORKERS
        and set(adaptive_budget_by_worker) == ACTIVE_WORKERS
        and sum(adaptive_budget_by_worker.values()) == ADAPTIVE_TOTAL_NODES
        and adaptive_nodes_by_worker == adaptive_budget_by_worker
        and totals["adaptive_tasks"] == len(adaptive_completed_ids)
        and totals["adaptive_nodes"] == ADAPTIVE_TOTAL_NODES
        and adaptive_remaining == 0
        and not adaptive_inflight
        and all(adaptive_tasks_by_worker[wid] > 0 for wid in ACTIVE_WORKERS)
        and sum(adaptive_nodes_by_worker.values()) == ADAPTIVE_TOTAL_NODES
        and local_worker_rc == 0
        and not errors
    )

    if not passed:
        return 1

    log("MF_FRAMED_TCP_ADAPTIVE_RECOVERY_PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

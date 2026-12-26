#!/usr/bin/env python3
"""Remote worker for same-connection directional FP4 window sweep."""

from __future__ import annotations

import os
import queue
import socket
import struct
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from mf_tcp_protocol import (
    DONE, HELLO, RESULT, TASK, Frame, NATIVE_ENABLED,
    recv_frame, recv_frame_into, send_frame, send_frame_buffer,
    transform_fp4_packed_into,
)

WORKER_ID = 2
TASK_BASE = 630000
TASKS_PER_PHASE = 256
NODE_COUNT = 32768
WINDOW_SEQUENCE = (32, 64, 128, 256, 256, 128, 64, 32)
MAX_WINDOW = max(WINDOW_SEQUENCE)
CPU_WORKERS = 4
PACKED_BYTES = (NODE_COUNT + 1) // 2
SLAB_BYTES = 8 + PACKED_BYTES


@dataclass
class MemorySlot:
    slot_id: int
    inbound: bytearray
    outbound: bytearray


def run_phase(sock: socket.socket, phase_id: int, window: int) -> dict[str, float | int]:
    config = recv_frame(sock)
    expected_config = struct.pack("!IIII", phase_id, window, TASKS_PER_PHASE, NODE_COUNT)
    if (
        config.frame_type != HELLO
        or config.peer_id != 1
        or config.sequence != phase_id
        or config.payload != expected_config
    ):
        raise RuntimeError("directional sweep phase configuration mismatch")
    send_frame(sock, Frame(HELLO, WORKER_ID, phase_id, b"MF_DIRECTIONAL_PHASE_READY"))

    free_slots: queue.Queue[MemorySlot] = queue.Queue(maxsize=window)
    results: queue.Queue[tuple[MemorySlot, int, int] | None] = queue.Queue(maxsize=window)
    for slot_id in range(window):
        free_slots.put(MemorySlot(slot_id, bytearray(SLAB_BYTES), bytearray(SLAB_BYTES)))

    slots_in_use = 0
    max_slots_in_use = 0
    slots_lock = threading.Lock()
    failures: list[BaseException] = []
    sent_results = 0
    sent_bytes = 0
    compute_seconds = 0.0
    compute_lock = threading.Lock()

    def send_results() -> None:
        nonlocal slots_in_use, sent_results, sent_bytes
        try:
            while True:
                item = results.get()
                if item is None:
                    if failures:
                        return
                    send_frame(sock, Frame(DONE, WORKER_ID, phase_id, b"MF_PHASE_DONE"))
                    return
                slot, sequence, payload_length = item
                send_frame_buffer(
                    sock, RESULT, WORKER_ID, sequence,
                    memoryview(slot.outbound)[:payload_length],
                )
                sent_results += 1
                sent_bytes += payload_length
                with slots_lock:
                    slots_in_use -= 1
                free_slots.put(slot)
        except BaseException as exc:
            failures.append(exc)
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

    sender = threading.Thread(target=send_results, name=f"mf-sweep-{window}-uplink", daemon=True)
    sender.start()
    received_tasks = 0
    max_slots_in_use = 0
    phase_started = time.perf_counter()

    with ThreadPoolExecutor(max_workers=min(CPU_WORKERS, window)) as executor:
        for _ in range(TASKS_PER_PHASE + 1):
            slot = free_slots.get()
            with slots_lock:
                slots_in_use += 1
                max_slots_in_use = max(max_slots_in_use, slots_in_use)
            try:
                frame = recv_frame_into(sock, slot.inbound)
            except BaseException:
                with slots_lock:
                    slots_in_use -= 1
                free_slots.put(slot)
                raise

            if frame.frame_type == DONE:
                with slots_lock:
                    slots_in_use -= 1
                free_slots.put(slot)
                if (
                    frame.peer_id != 1
                    or frame.sequence != phase_id
                    or bytes(frame.payload) != b"MF_TASKS_SENT"
                ):
                    raise RuntimeError("directional sweep task-stream end mismatch")
                break

            if (
                frame.frame_type != TASK
                or frame.peer_id != 1
                or frame.sequence >= TASKS_PER_PHASE
            ):
                raise RuntimeError("invalid directional sweep task frame")
            received_tasks += 1

            def compute(slot_owned=slot, payload=frame.payload, sequence=frame.sequence):
                nonlocal compute_seconds
                task_id, count = struct.unpack_from("!II", payload, 0)
                expected_id = TASK_BASE + phase_id * 1000 + sequence
                if task_id != expected_id or count != NODE_COUNT or len(payload) != SLAB_BYTES:
                    raise RuntimeError("directional sweep task identity/count mismatch")
                struct.pack_into("!II", slot_owned.outbound, 0, task_id, count)
                started = time.perf_counter()
                transform_fp4_packed_into(
                    payload[8:], memoryview(slot_owned.outbound)[8:],
                    count, WORKER_ID, sequence,
                )
                elapsed = time.perf_counter() - started
                with compute_lock:
                    compute_seconds += elapsed
                return SLAB_BYTES

            future = executor.submit(compute)

            def completed(done_future, owned_slot=slot, sequence=frame.sequence):
                try:
                    results.put((owned_slot, sequence, done_future.result()))
                except BaseException as exc:
                    failures.append(exc)
                    try:
                        sock.shutdown(socket.SHUT_RDWR)
                    except OSError:
                        pass
                    results.put(None)

            future.add_done_callback(completed)
        else:
            raise RuntimeError("directional coordinator did not close task phase")

    if received_tasks != TASKS_PER_PHASE:
        raise RuntimeError("directional window worker received the wrong task count")
    results.put(None)
    sender.join(timeout=120)
    if sender.is_alive():
        raise TimeoutError("directional sweep worker sender did not terminate")
    if failures:
        raise RuntimeError("directional sweep worker failed") from failures[0]
    if sent_results != TASKS_PER_PHASE or max_slots_in_use > window:
        raise RuntimeError("directional window worker result or slab bound failed")

    elapsed = time.perf_counter() - phase_started
    print(
        "MF_DIRECTIONAL_SWEEP_WORKER_PHASE",
        "PHASE", phase_id,
        "WINDOW", window,
        "RESULTS", sent_results,
        "MAX_SLABS", max_slots_in_use,
        "SLOT_CAPACITY", window,
        "CPU_KERNEL_SECONDS", round(compute_seconds, 6),
        "ELAPSED_SECONDS", round(elapsed, 6),
        flush=True,
    )
    return {
        "results": sent_results,
        "max_slabs": max_slots_in_use,
        "kernel_seconds": compute_seconds,
    }


def main() -> None:
    if not NATIVE_ENABLED:
        raise SystemExit("native MatrixFlow C transport is required")
    host = os.environ["MF_DIRECTIONAL_HOST"]
    port = int(os.environ["MF_DIRECTIONAL_PORT"])
    with socket.create_connection((host, port), timeout=90) as sock:
        sock.settimeout(180)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        send_frame(sock, Frame(HELLO, WORKER_ID, 0, b"MF_DIRECTIONAL_SWEEP_WORKER_READY"))
        hello = recv_frame(sock)
        if (
            hello.frame_type != HELLO
            or hello.peer_id != 1
            or hello.payload != b"MF_DIRECTIONAL_SWEEP_COORDINATOR_READY"
        ):
            raise RuntimeError("directional sweep coordinator HELLO mismatch")

        for phase_id, window in enumerate(WINDOW_SEQUENCE, start=1):
            run_phase(sock, phase_id, window)

        finish = recv_frame(sock)
        if (
            finish.frame_type != DONE
            or finish.peer_id != 1
            or finish.sequence != len(WINDOW_SEQUENCE)
            or finish.payload != b"MF_DIRECTIONAL_SWEEP_FINISH"
        ):
            raise RuntimeError("directional sweep finish marker mismatch")
        send_frame(
            sock,
            Frame(DONE, WORKER_ID, len(WINDOW_SEQUENCE), b"MF_DIRECTIONAL_SWEEP_WORKER_DONE"),
        )
    print("MF_DIRECTIONAL_SWEEP_WORKER_PASS", flush=True)


if __name__ == "__main__":
    main()

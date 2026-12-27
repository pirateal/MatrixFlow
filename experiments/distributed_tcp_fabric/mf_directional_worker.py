#!/usr/bin/env python3
"""Directional FP4 worker with bounded memory slabs and concurrent up/down dataflow."""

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
    DONE,
    HELLO,
    RESULT,
    TASK,
    Frame,
    NATIVE_ENABLED,
    recv_frame,
    recv_frame_into,
    send_frame,
    send_frame_buffer,
    transform_fp4_packed_into,
)

WORKER_ID = 2
TASK_BASE = 520000
TASK_COUNT = 128
NODE_COUNT = 32768
WINDOW = 16
CPU_WORKERS = 4
PACKED_BYTES = (NODE_COUNT + 1) // 2
SLAB_BYTES = 8 + PACKED_BYTES


@dataclass
class MemorySlot:
    slot_id: int
    inbound: bytearray
    outbound: bytearray


def main() -> None:
    if not NATIVE_ENABLED:
        raise SystemExit("native MatrixFlow C transport is required")
    host = os.environ["MF_DIRECTIONAL_HOST"]
    port = int(os.environ["MF_DIRECTIONAL_PORT"])

    sock = socket.create_connection((host, port), timeout=90)
    sock.settimeout(120)
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    try:
        send_frame(sock, Frame(HELLO, WORKER_ID, 0, b"MF_DIRECTIONAL_WORKER_READY"))
        hello = recv_frame(sock)
        if (
            hello.frame_type != HELLO
            or hello.peer_id != 1
            or hello.payload != b"MF_DIRECTIONAL_COORDINATOR_READY"
        ):
            raise RuntimeError("directional coordinator HELLO mismatch")

        free_slots: queue.Queue[MemorySlot] = queue.Queue(maxsize=WINDOW)
        results: queue.Queue[tuple[MemorySlot, int, int] | None] = queue.Queue(maxsize=WINDOW)
        for slot_id in range(WINDOW):
            free_slots.put(
                MemorySlot(slot_id, bytearray(SLAB_BYTES), bytearray(SLAB_BYTES))
            )

        slots_in_use = 0
        max_slots_in_use = 0
        slots_lock = threading.Lock()
        failures: list[BaseException] = []
        sent_results = 0
        sent_result_bytes = 0
        total_compute_seconds = 0.0
        compute_lock = threading.Lock()
        started = time.perf_counter()

        def send_results() -> None:
            nonlocal sent_results, sent_result_bytes, slots_in_use
            try:
                while True:
                    item = results.get()
                    if item is None:
                        if failures:
                            return
                        send_frame(sock, Frame(DONE, WORKER_ID, TASK_COUNT, b"MF_WORKER_DONE"))
                        return
                    slot, sequence, payload_length = item
                    send_frame_buffer(
                        sock,
                        RESULT,
                        WORKER_ID,
                        sequence,
                        memoryview(slot.outbound)[:payload_length],
                    )
                    sent_results += 1
                    sent_result_bytes += payload_length
                    with slots_lock:
                        slots_in_use -= 1
                    free_slots.put(slot)
            except BaseException as exc:
                failures.append(exc)
                try:
                    sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass

        sender = threading.Thread(target=send_results, name="mf-uplink-sender", daemon=True)
        sender.start()

        def compute_task(slot: MemorySlot, frame_payload: memoryview, sequence: int) -> int:
            nonlocal total_compute_seconds
            task_id, count = struct.unpack_from("!II", frame_payload, 0)
            if task_id != TASK_BASE + sequence or count != NODE_COUNT:
                raise RuntimeError("directional task identity/count mismatch")
            if len(frame_payload) != SLAB_BYTES:
                raise RuntimeError("directional input slab length mismatch")

            struct.pack_into("!II", slot.outbound, 0, task_id, count)
            compute_started = time.perf_counter()
            transform_fp4_packed_into(
                frame_payload[8:],
                memoryview(slot.outbound)[8:],
                count,
                WORKER_ID,
                sequence,
            )
            elapsed = time.perf_counter() - compute_started
            with compute_lock:
                total_compute_seconds += elapsed
            return SLAB_BYTES

        received_tasks = 0
        with ThreadPoolExecutor(max_workers=CPU_WORKERS) as executor:
            for _ in range(TASK_COUNT + 1):
                slot = free_slots.get()
                with slots_lock:
                    slots_in_use += 1
                    max_slots_in_use = max(max_slots_in_use, slots_in_use)

                try:
                    frame = recv_frame_into(sock, slot.inbound)
                except BaseException:
                    free_slots.put(slot)
                    with slots_lock:
                        slots_in_use -= 1
                    raise

                if frame.frame_type == DONE:
                    free_slots.put(slot)
                    with slots_lock:
                        slots_in_use -= 1
                    if (
                        frame.peer_id != 1
                        or frame.sequence != TASK_COUNT
                        or bytes(frame.payload) != b"MF_TASKS_SENT"
                    ):
                        raise RuntimeError("coordinator task-stream completion mismatch")
                    break

                if frame.frame_type != TASK or frame.peer_id != 1:
                    raise RuntimeError("expected coordinator directional TASK frame")
                if frame.sequence >= TASK_COUNT:
                    raise RuntimeError("directional task sequence out of range")

                received_tasks += 1
                future = executor.submit(
                    compute_task, slot, frame.payload, frame.sequence
                )

                def completed(done_future, owned_slot=slot, sequence=frame.sequence):
                    try:
                        length = done_future.result()
                        results.put((owned_slot, sequence, length))
                    except BaseException as exc:
                        failures.append(exc)
                        try:
                            sock.shutdown(socket.SHUT_RDWR)
                        except OSError:
                            pass
                        results.put(None)

                future.add_done_callback(completed)
            else:
                raise RuntimeError("coordinator did not send task-stream completion marker")

        # All compute jobs and callbacks have finished before the writer sentinel.
        if received_tasks != TASK_COUNT:
            raise RuntimeError(f"worker received {received_tasks} tasks, expected {TASK_COUNT}")
        if failures:
            raise RuntimeError("directional compute worker failed") from failures[0]
        results.put(None)
        sender.join(timeout=120)
        if sender.is_alive():
            raise TimeoutError("directional uplink sender did not terminate")

        elapsed = time.perf_counter() - started
        print(
            "MF_DIRECTIONAL_WORKER_SUMMARY",
            "RESULTS_SENT", sent_results,
            "UPLINK_BYTES", sent_result_bytes,
            "MAX_SLABS_IN_USE", max_slots_in_use,
            "SLOT_CAPACITY", WINDOW,
            "CPU_KERNEL_SECONDS", round(total_compute_seconds, 6),
            "ELAPSED_SECONDS", round(elapsed, 6),
            flush=True,
        )
        if sent_results != TASK_COUNT or max_slots_in_use > WINDOW:
            raise RuntimeError("directional worker did not complete the bounded memory stream")
        print("MF_DIRECTIONAL_WORKER_PASS", flush=True)
    finally:
        sock.close()


if __name__ == "__main__":
    main()

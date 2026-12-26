#!/usr/bin/env python3
"""Remote bounded-slab FP4 worker with live occupancy feedback for AIMD credits."""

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
TASK_BASE = 810000
MIN_WINDOW = 8
MAX_WINDOW = 128
CPU_WORKERS = 4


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
    sock.settimeout(180)
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    try:
        send_frame(sock, Frame(HELLO, WORKER_ID, 0, b"MF_ADAPTIVE_CREDIT_WORKER_READY"))
        config = recv_frame(sock)
        if (
            config.frame_type != HELLO
            or config.peer_id != 1
            or config.sequence != 0
            or len(config.payload) != 20
        ):
            raise RuntimeError("adaptive credit coordinator configuration missing")

        task_count, node_count, min_window, start_window, max_window = struct.unpack(
            "!IIIII", config.payload
        )
        if (
            task_count < 1
            or node_count < 1
            or min_window != MIN_WINDOW
            or start_window < min_window
            or max_window != MAX_WINDOW
            or not (min_window <= start_window <= max_window)
        ):
            raise RuntimeError("adaptive credit configuration is invalid")

        packed_bytes = (node_count + 1) // 2
        slab_bytes = 8 + packed_bytes
        send_frame(
            sock,
            Frame(HELLO, WORKER_ID, 0, b"MF_ADAPTIVE_CREDIT_WORKER_CONFIGURED"),
        )

        free_slots: queue.Queue[MemorySlot] = queue.Queue(maxsize=max_window)
        results: queue.Queue[tuple[MemorySlot, int, int] | None] = queue.Queue(maxsize=max_window)
        for slot_id in range(max_window):
            free_slots.put(
                MemorySlot(slot_id, bytearray(slab_bytes), bytearray(slab_bytes))
            )

        slots_in_use = 0
        max_slots_in_use = 0
        slots_lock = threading.Lock()
        failures: list[BaseException] = []
        received_tasks = 0
        sent_results = 0
        sent_result_bytes = 0
        total_compute_seconds = 0.0
        compute_lock = threading.Lock()
        started = time.perf_counter()
        worker_process_cpu_started = time.process_time()
        seen_sequences: set[int] = set()

        def send_results() -> None:
            nonlocal slots_in_use, sent_results, sent_result_bytes
            try:
                while True:
                    item = results.get()
                    if item is None:
                        if failures:
                            return
                        send_frame(
                            sock,
                            Frame(DONE, WORKER_ID, task_count, b"MF_ADAPTIVE_WORKER_DONE"),
                        )
                        return
                    slot, sequence, payload_length = item
                    with slots_lock:
                        occupancy = slots_in_use
                    send_frame_buffer(
                        sock,
                        RESULT,
                        WORKER_ID,
                        sequence,
                        memoryview(slot.outbound)[:payload_length],
                        flags=min(occupancy, 65535),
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

        sender = threading.Thread(
            target=send_results, name="mf-adaptive-credit-uplink", daemon=True
        )
        sender.start()

        def compute_task(slot: MemorySlot, payload: memoryview, sequence: int) -> int:
            nonlocal total_compute_seconds
            task_id, count = struct.unpack_from("!II", payload, 0)
            if (
                task_id != TASK_BASE + sequence
                or count != node_count
                or len(payload) != slab_bytes
            ):
                raise RuntimeError("adaptive credit task identity/count mismatch")
            struct.pack_into("!II", slot.outbound, 0, task_id, count)
            compute_started = time.perf_counter()
            transform_fp4_packed_into(
                payload[8:],
                memoryview(slot.outbound)[8:],
                count,
                WORKER_ID,
                sequence,
            )
            elapsed = time.perf_counter() - compute_started
            with compute_lock:
                total_compute_seconds += elapsed
            return slab_bytes

        with ThreadPoolExecutor(max_workers=CPU_WORKERS) as executor:
            while True:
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
                        or frame.sequence != task_count
                        or bytes(frame.payload) != b"MF_ADAPTIVE_TASKS_SENT"
                    ):
                        raise RuntimeError("adaptive credit task-stream terminator mismatch")
                    break

                if (
                    frame.frame_type != TASK
                    or frame.peer_id != 1
                    or frame.sequence >= task_count
                    or frame.sequence in seen_sequences
                ):
                    raise RuntimeError("invalid or duplicate adaptive credit task")
                seen_sequences.add(frame.sequence)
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

        if received_tasks != task_count:
            raise RuntimeError(
                f"worker received {received_tasks} tasks, expected {task_count}"
            )
        if failures:
            raise RuntimeError("adaptive credit compute worker failed") from failures[0]

        # Executor shutdown above guarantees all callbacks have completed.
        results.put(None)
        sender.join(timeout=180)
        if sender.is_alive():
            raise TimeoutError("adaptive credit result sender did not terminate")
        if failures:
            raise RuntimeError("adaptive credit result sender failed") from failures[0]

        finish = recv_frame(sock)
        if (
            finish.frame_type != DONE
            or finish.peer_id != 1
            or finish.sequence != task_count
            or finish.payload != b"MF_ADAPTIVE_FINISH"
        ):
            raise RuntimeError("adaptive credit coordinator final marker mismatch")
        send_frame(
            sock,
            Frame(DONE, WORKER_ID, task_count, b"MF_ADAPTIVE_WORKER_FINISH"),
        )

        elapsed = time.perf_counter() - started
        worker_process_cpu = time.process_time() - worker_process_cpu_started
        if (
            sent_results != task_count
            or len(seen_sequences) != task_count
            or max_slots_in_use > max_window
            or slots_in_use != 0
        ):
            raise RuntimeError("adaptive credit worker totals or memory bound failed")

        print(
            "MF_ADAPTIVE_WORKER_SUMMARY",
            "TASKS_RECEIVED", received_tasks,
            "RESULTS_SENT", sent_results,
            "MAX_SLABS_IN_USE", max_slots_in_use,
            "SLOT_CAPACITY", max_window,
            "CPU_KERNEL_SECONDS", round(total_compute_seconds, 6),
            "PROCESS_CPU_SECONDS", round(worker_process_cpu, 6),
            "SECONDS", round(elapsed, 6),
            flush=True,
        )
        print("MF_ADAPTIVE_CREDIT_WORKER_PASS", flush=True)
    finally:
        sock.close()


if __name__ == "__main__":
    main()

# Repeat the instrumented worker process-CPU measurement on a fresh relay session.

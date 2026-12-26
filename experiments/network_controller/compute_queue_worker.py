#!/usr/bin/env python3
"""MatrixFlow durable-queue CPU worker for deterministic INT8 matrix-vector tiles."""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import struct
import time

from agent import NetworkAgent
from protocol import decode_frame, encode_frame

TASK_TYPE = "matrixflow.int8_matvec.v1"
MAX_TASK_PAYLOAD_BYTES = 64 * 1024


def _signed_values(raw: bytes) -> list[int]:
    return [value if value < 128 else value - 256 for value in raw]


def make_task_payload(seed: int, rows: int = 128, columns: int = 128) -> bytes:
    if not (1 <= rows <= 256 and 1 <= columns <= 256):
        raise ValueError("matrix dimensions must be between 1 and 256")
    matrix = bytes(
        (((seed * 19 + row * 7 + column * 11) % 31) - 15) & 0xFF
        for row in range(rows)
        for column in range(columns)
    )
    vector = bytes(
        (((seed * 23 + column * 5) % 31) - 15) & 0xFF
        for column in range(columns)
    )
    return struct.pack("!HH", rows, columns) + matrix + vector


def compute_int8_matvec(payload: bytes) -> bytes:
    if len(payload) < 4:
        raise ValueError("INT8 MatVec payload is shorter than its dimensions")
    rows, columns = struct.unpack("!HH", payload[:4])
    expected_size = 4 + rows * columns + columns
    if rows < 1 or columns < 1 or len(payload) != expected_size:
        raise ValueError(
            f"invalid INT8 MatVec payload size: rows={rows} columns={columns} "
            f"expected={expected_size} actual={len(payload)}"
        )
    matrix = _signed_values(payload[4:4 + rows * columns])
    vector = _signed_values(payload[4 + rows * columns:])
    output = []
    for row in range(rows):
        offset = row * columns
        accumulator = 0
        for column in range(columns):
            accumulator += matrix[offset + column] * vector[column]
        output.append(accumulator)
    return struct.pack("!H", rows) + struct.pack(f"!{rows}q", *output)


def load_native_matvec(path: str | None):
    """Load the compiled MatrixFlow INT8 kernel; retain its shared library."""
    if not path:
        return None, None
    library = ctypes.CDLL(path)
    # Prefer the runtime-dispatched entry point. Older shared libraries
    # remain compatible through the portable scalar symbol.
    kernel = getattr(
        library,
        "mfrc_int8_matvec_auto",
        library.mfrc_int8_matvec,
    )
    int8_pointer = ctypes.POINTER(ctypes.c_int8)
    int64_pointer = ctypes.POINTER(ctypes.c_int64)
    kernel.argtypes = [
        int8_pointer,
        int8_pointer,
        ctypes.c_int32,
        ctypes.c_int32,
        int64_pointer,
    ]
    kernel.restype = ctypes.c_int
    return kernel, library


def native_matvec_backend(library) -> str:
    """Report the implementation selected by the runtime dispatcher."""
    try:
        available = library.mfrc_int8_matvec_avx2_available
    except AttributeError:
        return "native-c-scalar"
    available.argtypes = []
    available.restype = ctypes.c_int
    return "native-c-avx2" if available() else "native-c-portable"


def compute_int8_matvec_native(payload: bytes, kernel) -> bytes:
    """Execute the native C kernel using signed INT8 inputs and INT64 outputs."""
    if kernel is None:
        raise ValueError("native INT8 kernel is not loaded")
    if len(payload) < 4:
        raise ValueError("INT8 MatVec payload is shorter than its dimensions")
    rows, columns = struct.unpack("!HH", payload[:4])
    expected_size = 4 + rows * columns + columns
    if rows < 1 or columns < 1 or len(payload) != expected_size:
        raise ValueError(
            f"invalid INT8 MatVec payload size: rows={rows} columns={columns} "
            f"expected={expected_size} actual={len(payload)}"
        )
    matrix_raw = payload[4:4 + rows * columns]
    vector_raw = payload[4 + rows * columns:]
    matrix = (ctypes.c_int8 * len(matrix_raw)).from_buffer_copy(matrix_raw)
    vector = (ctypes.c_int8 * len(vector_raw)).from_buffer_copy(vector_raw)
    output = (ctypes.c_int64 * rows)()
    status = kernel(matrix, vector, rows, columns, output)
    if status != 0:
        raise RuntimeError(f"native INT8 MatVec kernel returned status {status}")
    return struct.pack("!H", rows) + struct.pack(f"!{rows}q", *output)


def self_test() -> None:
    known = (
        struct.pack("!HH", 2, 3)
        + bytes([1, 2, 3, 4, 5, 6])
        + bytes([7, 8, 9])
    )
    expected = struct.pack("!H", 2) + struct.pack("!2q", 50, 122)
    if compute_int8_matvec(known) != expected:
        raise AssertionError("known Python INT8 MatVec result mismatch")

    kernel, library = load_native_matvec(os.environ.get("MFRC_MATVEC_LIB"))
    if kernel is not None:
        native_known = compute_int8_matvec_native(known, kernel)
        if native_known != expected:
            raise AssertionError("known native INT8 MatVec result mismatch")

    for seed in (0, 7, 63):
        payload = make_task_payload(seed)
        reference = compute_int8_matvec(payload)
        if len(reference) != 2 + 128 * 8:
            raise AssertionError(f"unexpected INT8 MatVec output size for seed {seed}")
        if kernel is not None:
            native_result = compute_int8_matvec_native(payload, kernel)
            if native_result != reference:
                raise AssertionError(
                    f"native/Python INT8 MatVec mismatch for seed {seed}"
                )

    # Exercise vector widths, odd tails, and a longer accumulation path. The
    # AVX2 implementation must match the portable Python reference exactly.
    for rows, columns, seed in ((1, 1, 3), (2, 15, 5), (3, 16, 9), (7, 17, 11), (5, 255, 19)):
        payload = make_task_payload(seed, rows=rows, columns=columns)
        reference = compute_int8_matvec(payload)
        if kernel is not None:
            native_result = compute_int8_matvec_native(payload, kernel)
            if native_result != reference:
                raise AssertionError(
                    f"native/Python INT8 MatVec tail mismatch "
                    f"shape={rows}x{columns} seed={seed}"
                )
    if kernel is not None:
        assert library is not None
        backend = native_matvec_backend(library)
        print(
            f"MFC_INT8_MATVEC_NATIVE_C=PASS backend={backend} "
            "reference=python-int64",
            flush=True,
        )
    print("MFC_INT8_MATVEC_SELF_TEST=PASS", flush=True)


def _claim(client: NetworkAgent, queue_name: str):
    body = json.dumps(
        {"queue_name": queue_name, "lease_seconds": 180},
        separators=(",", ":"),
    ).encode("utf-8")
    status, raw = client.request("POST", "/v1/tasks/claim", body)
    if status == 204:
        return None
    if status != 200:
        client.parse_json(status, raw)
        raise RuntimeError(f"task claim failed with HTTP {status}")
    metadata, payload = decode_frame(raw, MAX_TASK_PAYLOAD_BYTES)
    if metadata.get("task_type") != TASK_TYPE:
        raise RuntimeError(f"unsupported task type: {metadata.get('task_type')!r}")
    if metadata.get("payload_sha256") != hashlib.sha256(payload).hexdigest():
        raise RuntimeError("claimed task payload checksum mismatch")
    return metadata, payload


def _complete(client: NetworkAgent, task: dict, worker_id: str, result: bytes) -> None:
    heartbeat = json.dumps(
        {
            "task_id": task["task_id"],
            "lease_token": task["lease_token"],
            "lease_seconds": 180,
        },
        separators=(",", ":"),
    ).encode("utf-8")
    status, raw = client.request("POST", "/v1/tasks/heartbeat", heartbeat)
    if client.parse_json(status, raw).get("ok") is not True:
        raise RuntimeError(f"heartbeat rejected for {task['task_id']}")

    frame = encode_frame(
        {
            "task_id": task["task_id"],
            "lease_token": task["lease_token"],
            "worker_id": worker_id,
        },
        result,
        MAX_TASK_PAYLOAD_BYTES,
    )
    status, raw = client.request(
        "POST", "/v1/tasks/complete", frame,
        "application/vnd.matrixflow.frame",
    )
    if client.parse_json(status, raw).get("ok") is not True:
        raise RuntimeError(f"completion rejected for {task['task_id']}")


def _fail(client: NetworkAgent, task: dict, error: BaseException) -> None:
    body = json.dumps(
        {
            "task_id": task.get("task_id"),
            "lease_token": task.get("lease_token"),
            "error": f"{type(error).__name__}: {error}"[:1000],
            "retry_delay_seconds": 0.25,
        },
        separators=(",", ":"),
    ).encode("utf-8")
    status, raw = client.request("POST", "/v1/tasks/fail", body)
    value = client.parse_json(status, raw)
    if value.get("ok") is not True:
        raise RuntimeError(f"failed-task report rejected: {value}") from error


def run_worker(
    url: str,
    worker_id: str,
    token: str,
    queue_name: str,
    max_tasks: int,
    idle_timeout: float,
) -> int:
    if not token or len(token) < 24:
        raise ValueError("OIDC token is missing or too short")
    native_kernel, native_library = load_native_matvec(
        os.environ.get("MFRC_MATVEC_LIB")
    )
    backend = (
        native_matvec_backend(native_library)
        if native_kernel is not None and native_library is not None
        else "python-reference"
    )
    client = NetworkAgent(url, worker_id, token, timeout=45)
    started = time.monotonic()
    last_work = started
    completed = 0
    try:
        info = client.connect(f"matrixflow-{worker_id}-durable-compute")
        print(
            f"MFC_COMPUTE_WORKER=CONNECTED user={info.get('user_id')} queue={queue_name}",
            flush=True,
        )
        while True:
            claimed = _claim(client, queue_name)
            if claimed is None:
                if max_tasks and completed >= max_tasks:
                    break
                if time.monotonic() - last_work >= idle_timeout:
                    break
                time.sleep(0.5)
                continue

            task, payload = claimed
            task_started = time.monotonic()
            try:
                if native_kernel is None:
                    result = compute_int8_matvec(payload)
                else:
                    result = compute_int8_matvec_native(payload, native_kernel)
                _complete(client, task, worker_id, result)
            except BaseException as exc:
                try:
                    _fail(client, task, exc)
                except Exception as fail_exc:
                    print(
                        f"MFC_TASK_FAIL_REPORT=ERROR task={task.get('task_id')} "
                        f"reason={type(fail_exc).__name__}:{fail_exc}",
                        flush=True,
                    )
                raise

            completed += 1
            last_work = time.monotonic()
            print(
                f"MFC_TASK_COMPLETE=PASS worker={worker_id} task={task['task_id']} "
                f"input_bytes={len(payload)} result_bytes={len(result)} "
                f"result_sha256={hashlib.sha256(result).hexdigest()} "
                f"backend={backend} "
                f"seconds={time.monotonic() - task_started:.6f}",
                flush=True,
            )
            if max_tasks and completed >= max_tasks:
                break

        if max_tasks and completed != max_tasks:
            raise TimeoutError(
                f"{worker_id} completed {completed}/{max_tasks} required tasks "
                f"from queue {queue_name!r}"
            )
        print(
            f"MFC_COMPUTE_WORKER_SUMMARY=PASS worker={worker_id} queue={queue_name} "
            f"tasks={completed} backend={backend} "
            f"elapsed_seconds={time.monotonic() - started:.3f}",
            flush=True,
        )
        return completed
    finally:
        client.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url")
    parser.add_argument("--user-id")
    parser.add_argument("--token-env", default="MFC_TOKEN")
    parser.add_argument("--queue-name")
    parser.add_argument("--max-tasks", type=int, default=0)
    parser.add_argument("--idle-timeout", type=float, default=15.0)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return 0
    if not all((args.url, args.user_id, args.queue_name)):
        parser.error("--url, --user-id and --queue-name are required")
    run_worker(
        args.url,
        args.user_id,
        os.environ.get(args.token_env, ""),
        args.queue_name,
        args.max_tasks,
        args.idle_timeout,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

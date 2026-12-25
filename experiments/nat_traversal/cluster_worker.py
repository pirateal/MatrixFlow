#!/usr/bin/env python3
"""MatrixFlow worker using one reusable IPv4 HTTPS connection to the gateway."""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import http.client
import json
import os
import secrets
import socket
import ssl
import sys
import time
from urllib.parse import urlsplit


def load_native_matvec():
    """Load the optional compiled C kernel once per worker process."""
    library_path = os.environ.get("MFRC_MATVEC_LIB", "")
    if not library_path or not os.path.isfile(library_path):
        return None, None

    library = ctypes.CDLL(library_path)
    function = library.mfrc_int8_matvec
    int8_pointer = ctypes.POINTER(ctypes.c_int8)
    int64_pointer = ctypes.POINTER(ctypes.c_int64)
    function.argtypes = [
        int8_pointer, int8_pointer, ctypes.c_int32, ctypes.c_int32, int64_pointer
    ]
    function.restype = ctypes.c_int
    return function, library


def compute_int8_matvec(matrix_raw: bytes, vector_raw: bytes,
                        rows: int, columns: int, native_function=None):
    """Return exact int64 outputs and the implementation used."""
    if native_function is not None:
        matrix_buffer = (ctypes.c_int8 * len(matrix_raw)).from_buffer_copy(matrix_raw)
        vector_buffer = (ctypes.c_int8 * len(vector_raw)).from_buffer_copy(vector_raw)
        output_buffer = (ctypes.c_int64 * rows)()
        status = native_function(
            matrix_buffer, vector_buffer, ctypes.c_int32(rows),
            ctypes.c_int32(columns), output_buffer
        )
        if status != 0:
            raise RuntimeError(f"native INT8 MatVec kernel returned status {status}")
        return list(output_buffer), "native-c"

    def signed_values(raw: bytes) -> list[int]:
        return [value if value < 128 else value - 256 for value in raw]

    matrix = signed_values(matrix_raw)
    vector = signed_values(vector_raw)
    output = []
    for row in range(rows):
        offset = row * columns
        accumulator = 0
        for col in range(columns):
            accumulator += matrix[offset + col] * vector[col]
        output.append(accumulator)
    return output, "python-fallback"


class IPv4HTTPSConnection(http.client.HTTPSConnection):
    """HTTPSConnection that records and uses IPv4 socket connections."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.connect_count = 0

    def connect(self) -> None:
        addresses = socket.getaddrinfo(
            self.host, self.port, socket.AF_INET, socket.SOCK_STREAM
        )
        last_error = None
        for family, socktype, proto, _canonname, sockaddr in addresses:
            sock = socket.socket(family, socktype, proto)
            try:
                sock.settimeout(self.timeout)
                if self.source_address:
                    sock.bind(self.source_address)
                sock.connect(sockaddr)
                self.sock = self._context.wrap_socket(sock, server_hostname=self.host)
                self.connect_count += 1
                return
            except OSError as exc:
                last_error = exc
                sock.close()
        if last_error is not None:
            raise last_error
        raise OSError(f"No IPv4 address available for {self.host}")


class GatewayClient:
    """Reuses one TLS/TCP connection for registration, poll, result and timing."""

    def __init__(self, url: str, oidc_token: str, timeout: float):
        parsed = urlsplit(url)
        if not parsed.hostname:
            raise ValueError("gateway URL must contain a hostname")
        if parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ValueError("gateway URL cannot contain credentials, query or fragment")
        self.path_prefix = parsed.path.rstrip("/")
        self.oidc_token = oidc_token
        if parsed.scheme == "https":
            self.connection = IPv4HTTPSConnection(
                parsed.hostname,
                parsed.port or 443,
                timeout=timeout,
                context=ssl.create_default_context(),
            )
            self.connection_mode = "https-remote"
        elif parsed.scheme == "http" and parsed.hostname in ("127.0.0.1", "localhost"):
            self.connection = http.client.HTTPConnection(
                parsed.hostname, parsed.port or 80, timeout=timeout
            )
            self.connection.connect_count = 0
            self.connection_mode = "http-loopback"
        else:
            raise ValueError("only HTTPS remote or HTTP loopback gateway URLs are accepted")
        self.request_count = 0

    def request_raw(self, method: str, path: str, payload: dict | None = None,
                    timeout: float | None = None) -> tuple[int, bytes, float]:
        body = None if payload is None else json.dumps(
            payload, separators=(",", ":")
        ).encode("utf-8")
        headers = {
            "Authorization": f"Bearer {self.oidc_token}",
            "Accept": "application/json, application/vnd.matrixflow.frame",
            "Connection": "keep-alive",
        }
        if body is not None:
            headers["Content-Type"] = "application/json"

        previous_timeout = self.connection.timeout
        if timeout is not None:
            self.connection.timeout = timeout
            if self.connection.sock is not None:
                self.connection.sock.settimeout(timeout)

        started = time.perf_counter_ns()
        try:
            self.connection.request(
                method, f"{self.path_prefix}{path}", body=body, headers=headers
            )
            response = self.connection.getresponse()
            raw = response.read(2 * 1024 * 1024)
            status = response.status
            elapsed_ms = (time.perf_counter_ns() - started) / 1_000_000
            self.request_count += 1
            if response.will_close:
                self.connection.close()
            return status, raw, elapsed_ms
        finally:
            self.connection.timeout = previous_timeout
            if self.connection.sock is not None:
                self.connection.sock.settimeout(previous_timeout)

    def request_json(self, method: str, path: str, payload: dict | None = None,
                     timeout: float | None = None) -> tuple[int, dict, float]:
        status, raw, elapsed_ms = self.request_raw(method, path, payload, timeout)
        return status, json.loads(raw), elapsed_ms

    def close(self) -> None:
        self.connection.close()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True)
    parser.add_argument("--worker-id", required=True)
    parser.add_argument("--role", choices=("remote", "gateway-local"), default="remote")
    parser.add_argument("--timeout", type=float, default=25.0)
    args = parser.parse_args()

    oidc_token = os.environ.get("MFRC_OIDC_TOKEN", "")
    if not oidc_token or oidc_token.count(".") != 2:
        parser.error("MFRC_OIDC_TOKEN must contain a GitHub Actions OIDC JWT")

    native_kernel, native_library = load_native_matvec()
    kernel_backend = "native-c" if native_kernel is not None else "python-fallback"
    worker_started = time.perf_counter_ns()
    client = GatewayClient(args.url, oidc_token, args.timeout)
    try:
        status, registration, register_ms = client.request_json(
            "POST", "/v1/register",
            {"worker_id": args.worker_id, "cpu_count": 1, "worker_role": args.role},
        )
        if status != 200 or registration.get("ok") is not True:
            raise RuntimeError(f"registration rejected: {registration}")

        poll_path = f"/v1/poll-binary?worker_id={args.worker_id}&wait=22"
        status, frame, poll_ms = client.request_raw(
            "GET", poll_path, timeout=args.timeout + 5
        )
        if status != 200 or len(frame) < 8 or frame[:4] != b"MFR1":
            raise RuntimeError(f"invalid or unavailable binary task frame: status={status}")
        header_size = int.from_bytes(frame[4:8], "big")
        if header_size < 2 or header_size > 4096 or len(frame) < 8 + header_size:
            raise RuntimeError("binary task header length is invalid")
        task = json.loads(frame[8:8 + header_size])
        payload = frame[8 + header_size:]
        if task.get("payload_encoding") != "raw-signed-int8":
            raise RuntimeError("unsupported task payload encoding")
        if len(payload) != task.get("payload_bytes"):
            raise RuntimeError("matrix/vector payload length mismatch")
        payload_sha256 = hashlib.sha256(payload).hexdigest()
        if payload_sha256 != task["payload_sha256"]:
            raise RuntimeError("worker payload checksum mismatch")
        if task.get("operation") != "INT8_MATVEC_V1" or task.get("payload_encoding") != "raw-signed-int8":
            raise RuntimeError("unsupported MatrixFlow operation or payload encoding")

        row_start = int(task["row_start"])
        row_count = int(task["row_count"])
        column_count = int(task["column_count"])
        matrix_bytes = int(task["matrix_payload_bytes"])
        vector_bytes = int(task["vector_payload_bytes"])
        if matrix_bytes != row_count * column_count or vector_bytes != column_count:
            raise RuntimeError("matrix/vector partition dimensions are inconsistent")
        if len(payload) != matrix_bytes + vector_bytes:
            raise RuntimeError("matrix/vector payload size mismatch")

        matrix_raw = payload[:matrix_bytes]
        vector_raw = payload[matrix_bytes:]
        if native_kernel is not None:
            python_started = time.perf_counter_ns()
            python_reference_y, _ = compute_int8_matvec(
                matrix_raw, vector_raw, row_count, column_count, None
            )
            python_reference_compute_ms = (
                time.perf_counter_ns() - python_started
            ) / 1_000_000

            native_started = time.perf_counter_ns()
            partial_y, kernel_backend = compute_int8_matvec(
                matrix_raw, vector_raw, row_count, column_count, native_kernel
            )
            native_compute_ms = (time.perf_counter_ns() - native_started) / 1_000_000
            if partial_y != python_reference_y:
                raise RuntimeError("native C kernel differs from Python reference")
            kernel_speedup = (
                python_reference_compute_ms / native_compute_ms
                if native_compute_ms > 0 else 0.0
            )
            compute_ms = native_compute_ms
        else:
            python_started = time.perf_counter_ns()
            partial_y, kernel_backend = compute_int8_matvec(
                matrix_raw, vector_raw, row_count, column_count, None
            )
            python_reference_compute_ms = (
                time.perf_counter_ns() - python_started
            ) / 1_000_000
            native_compute_ms = 0.0
            kernel_speedup = 1.0
            compute_ms = python_reference_compute_ms

        result_raw = json.dumps(partial_y, separators=(",", ":")).encode("utf-8")
        result_sha256 = hashlib.sha256(result_raw).hexdigest()
        work_sha256 = hashlib.sha256(payload + result_raw).hexdigest()
        worker_pre_result_ms = (time.perf_counter_ns() - worker_started) / 1_000_000
        client_timing = {
            "register_rtt_ms": round(register_ms, 3),
            "task_wait_ms": round(poll_ms, 3),
            "compute_ms": round(compute_ms, 3),
            "python_reference_compute_ms": round(python_reference_compute_ms, 3),
            "native_compute_ms": round(native_compute_ms, 3),
            "kernel_speedup": round(kernel_speedup, 3),
            "kernel_backend": kernel_backend,
            "worker_pre_result_ms": round(worker_pre_result_ms, 3),
            "tls_connections": client.connection.connect_count,
            # Register + task poll + result: three requests on one reusable session.
            "http_requests_per_worker": client.request_count + 1,
        }
        status, ack, result_ms = client.request_json(
            "POST", "/v1/result",
            {
                "worker_id": args.worker_id,
                "task_id": task["task_id"],
                "payload_sha256": payload_sha256,
                "work_sha256": work_sha256,
                "client_timing": client_timing,
                "row_start": row_start,
                "partial_y": partial_y,
                "result_sha256": result_sha256,
            },
        )
        if status != 200 or ack.get("accepted") is not True:
            raise RuntimeError(f"gateway did not accept result: {ack}")

        worker_total_ms = (time.perf_counter_ns() - worker_started) / 1_000_000

        print(f"WORKER_ID={args.worker_id}")
        try:
            os_threads = len(os.listdir("/proc/self/task"))
        except OSError:
            os_threads = -1
        try:
            cpu_affinity_count = len(os.sched_getaffinity(0))
        except (AttributeError, OSError):
            cpu_affinity_count = -1
        print("WORKER_PROCESS_COUNT=1")
        print(f"WORKER_OS_THREADS={os_threads}")
        print("COMPUTE_KERNEL_THREADS=1")
        print(f"WORKER_CPU_AFFINITY_COUNT={cpu_affinity_count}")
        print(f"WORKER_ROLE={args.role}")
        print(f"CONNECTION_MODE={client.connection_mode}")
        print("WORKER_REGISTER=PASS")
        print("BROADCAST_RECEIVE=PASS")
        print(f"PAYLOAD_BYTES={len(payload)}")
        print("PAYLOAD_ENCODING=raw-binary-int8-matvec")
        print(f"MATRIX_ROWS={row_count}")
        print(f"MATRIX_COLUMNS={column_count}")
        print(f"OUTPUT_ELEMENTS={len(partial_y)}")
        print(f"RESULT_SHA256={result_sha256}")
        print(f"PAYLOAD_SHA256={payload_sha256}")
        print(f"COMPUTE_MS={compute_ms:.3f}")
        print(f"PYTHON_REFERENCE_COMPUTE_MS={python_reference_compute_ms:.3f}")
        print(f"NATIVE_COMPUTE_MS={native_compute_ms:.3f}")
        print(f"KERNEL_SPEEDUP={kernel_speedup:.3f}")
        print(f"KERNEL_BACKEND={kernel_backend}")
        print(f"REGISTER_RTT_MS={register_ms:.3f}")
        print(f"TASK_POLL_RTT_MS={poll_ms:.3f}")
        print(f"WORKER_PRE_RESULT_MS={worker_pre_result_ms:.3f}")
        print(f"RESULT_POST_RTT_MS={result_ms:.3f}")
        print(f"WORKER_TOTAL_MS={worker_total_ms:.3f}")
        print(f"TLS_CONNECTIONS={client.connection.connect_count}")
        print(f"HTTP_REQUESTS={client.request_count}")
        print("CONNECTION_REUSE=PASS" if client.connection.connect_count == 1 else "CONNECTION_REUSE=PARTIAL")
        print("WORKER_RESULT_ACK=PASS")
        return 0
    except Exception as exc:
        print(f"WORKER_FAIL worker={args.worker_id} reason={type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    finally:
        client.close()


if __name__ == "__main__":
    raise SystemExit(main())

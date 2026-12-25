#!/usr/bin/env python3
"""Bounded MatrixFlow gateway for an eight-worker outbound-tunnel test.

This is a control-plane experiment, not a general-purpose reverse proxy or shell.
It binds to loopback and exposes registration, one broadcast task, results and a report.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import hmac
import json
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

MAX_REQUEST_BYTES = 32 * 1024
MAX_POLL_WAIT_SECONDS = 25
COLUMN_COUNT = 1024


def compact_json(value: object) -> bytes:
    return json.dumps(value, separators=(",", ":"), sort_keys=True).encode("utf-8")


class ClusterState:
    def __init__(self, run_id: str, oidc_verifier, expected_workers: int, payload_bytes: int):
        if expected_workers < 1 or expected_workers > 8:
            raise ValueError("expected_workers must be between 1 and 8")
        if payload_bytes < COLUMN_COUNT or payload_bytes > 256 * 1024:
            raise ValueError("payload_bytes must be between 1024 and 262144")
        if payload_bytes % COLUMN_COUNT:
            raise ValueError("payload_bytes must be divisible by 256")
        self.run_id = run_id
        self.oidc_verifier = oidc_verifier
        self.expected_workers = expected_workers
        self.column_count = COLUMN_COUNT
        self.matrix_bytes_per_worker = payload_bytes
        self.rows_per_worker = payload_bytes // self.column_count
        self.total_rows = self.rows_per_worker * expected_workers
        self.vector = [(col * 7 % 23) - 11 for col in range(self.column_count)]
        self.vector_raw = bytes(value & 0xFF for value in self.vector)
        self.expected_y = [
            sum((((row * 17 + col * 13) % 31) - 15) * self.vector[col]
                for col in range(self.column_count))
            for row in range(self.total_rows)
        ]
        self.task_id = f"mfrc-int8-matvec-{run_id}"
        self.started_ns = time.perf_counter_ns()
        self.lock = threading.RLock()
        self.condition = threading.Condition(self.lock)
        self.registrations: dict[str, dict] = {}
        self.results: dict[str, dict] = {}
        self.expected_payload_hashes: dict[str, str] = {}
        self.worker_timings: dict[str, dict] = {}
        self.broadcast_ns: int | None = None
        self.http_requests = 0
        self.request_bytes = 0
        self.response_bytes = 0
        self.binary_payload_bytes_sent = 0
        # The synthetic matrix uses a 31-state modular row pattern:
        # A[row, col] = ((row*17 + col*13) mod 31) - 15.
        # Precompute the 31 possible rows once, then assemble worker tiles by joining
        # byte strings rather than evaluating every element in the HTTP poll handler.
        self.row_patterns = tuple(
            bytes((((phase + col * 13) % 31) - 15) & 0xFF
                  for col in range(self.column_count))
            for phase in range(31)
        )
        self.row_pattern_cache_bytes = sum(len(row) for row in self.row_patterns)
        precompute_started = time.perf_counter_ns()
        self.worker_tasks: dict[str, tuple[dict, bytes]] = {}
        for worker_id in sorted(self.expected_ids):
            self.worker_tasks[worker_id] = self.build_worker_task(worker_id)
        self.payload_precompute_ms = (
            time.perf_counter_ns() - precompute_started
        ) / 1_000_000

    @property
    def expected_ids(self) -> set[str]:
        return {f"worker-{i}" for i in range(self.expected_workers)}

    def add_request_metrics(self, request_bytes: int, response_bytes: int,
                            binary_payload_bytes: int = 0) -> None:
        with self.lock:
            self.http_requests += 1
            self.request_bytes += request_bytes
            self.response_bytes += response_bytes
            self.binary_payload_bytes_sent += binary_payload_bytes

    def register(self, worker_id: str, cpu_count: int,
                 worker_role: str = "remote") -> tuple[int, dict]:
        if worker_id not in self.expected_ids:
            return 400, {"ok": False, "error": "worker_id_out_of_range"}
        if cpu_count < 1 or cpu_count > 4:
            return 400, {"ok": False, "error": "cpu_count_out_of_range"}
        if worker_role not in ("remote", "gateway-local"):
            return 400, {"ok": False, "error": "worker_role_out_of_range"}
        if worker_role == "gateway-local" and worker_id != "worker-0":
            return 400, {"ok": False, "error": "gateway_local_role_reserved_for_worker_0"}

        now = time.perf_counter_ns()
        with self.condition:
            if worker_id in self.registrations:
                return 409, {"ok": False, "error": "duplicate_worker"}
            self.registrations[worker_id] = {
                "worker_id": worker_id,
                "cpu_count": cpu_count,
                "worker_role": worker_role,
                "registered_ns": now,
            }
            if len(self.registrations) == self.expected_workers:
                self.broadcast_ns = time.perf_counter_ns()
                self.condition.notify_all()
            return 200, {
                "ok": True,
                "registered": len(self.registrations),
                "expected": self.expected_workers,
                "broadcast_ready": self.broadcast_ns is not None,
            }

    def build_worker_task(self, worker_id: str) -> tuple[dict, bytes]:
        worker_index = int(worker_id.rsplit("-", 1)[1])
        row_start = worker_index * self.rows_per_worker
        row_end = row_start + self.rows_per_worker
        matrix_raw = b"".join(
            self.row_patterns[(row * 17) % 31]
            for row in range(row_start, row_end)
        )
        raw_payload = matrix_raw + self.vector_raw
        payload_sha256 = hashlib.sha256(raw_payload).hexdigest()
        self.expected_payload_hashes[worker_id] = payload_sha256
        metadata = {
            "task_id": self.task_id,
            "operation": "INT8_MATVEC_V1",
            "row_start": row_start,
            "row_count": self.rows_per_worker,
            "column_count": self.column_count,
            "matrix_payload_bytes": len(matrix_raw),
            "vector_payload_bytes": len(self.vector_raw),
            "payload_bytes": len(raw_payload),
            "payload_sha256": payload_sha256,
            "payload_encoding": "raw-signed-int8",
        }
        return metadata, raw_payload

    def poll_binary(self, worker_id: str, wait_seconds: float) -> tuple[int, dict, bytes | None]:
        deadline = time.monotonic() + min(max(wait_seconds, 0.0), MAX_POLL_WAIT_SECONDS)
        with self.condition:
            if worker_id not in self.registrations:
                return 403, {"ok": False, "error": "worker_not_registered"}, None
            while self.broadcast_ns is None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return 202, {"ok": True, "task_ready": False}, None
                self.condition.wait(timeout=remaining)
            metadata, payload = self.worker_tasks[worker_id]
            return 200, metadata, payload

    def poll(self, worker_id: str, wait_seconds: float) -> tuple[int, dict]:
        status, metadata, raw_payload = self.poll_binary(worker_id, wait_seconds)
        if status != 200 or raw_payload is None:
            return status, metadata
        return 200, {
            "ok": True,
            "task_ready": True,
            "task": {
                **metadata,
                "payload_b64": base64.b64encode(raw_payload).decode("ascii"),
            },
        }

    def add_result(self, worker_id: str, task_id: str, payload_sha256: str,
                   work_sha256: str, client_timing: dict, row_start: int,
                   partial_y: list, result_sha256: str) -> tuple[int, dict]:
        with self.condition:
            if worker_id not in self.registrations:
                return 403, {"ok": False, "error": "worker_not_registered"}
            if task_id != self.task_id:
                return 409, {"ok": False, "error": "unknown_task"}
            expected_payload_hash = self.expected_payload_hashes.get(worker_id)
            if expected_payload_hash is None or not hmac.compare_digest(payload_sha256, expected_payload_hash):
                return 422, {"ok": False, "error": "payload_checksum_mismatch"}
            if worker_id in self.results:
                return 409, {"ok": False, "error": "duplicate_result"}
            if not isinstance(client_timing, dict):
                return 400, {"ok": False, "error": "client_timing_required"}
            required_timing_fields = (
                "register_rtt_ms", "task_wait_ms", "compute_ms",
                "python_reference_compute_ms", "native_compute_ms",
                "kernel_speedup", "kernel_backend", "worker_pre_result_ms",
                "tls_connections", "http_requests_per_worker",
            )
            if any(key not in client_timing for key in required_timing_fields):
                return 400, {"ok": False, "error": "missing_client_timing_field"}
            numeric_timing_fields = (
                "register_rtt_ms", "task_wait_ms", "compute_ms",
                "python_reference_compute_ms", "native_compute_ms",
                "kernel_speedup", "worker_pre_result_ms",
            )
            for key in numeric_timing_fields:
                value = client_timing[key]
                if (not isinstance(value, (int, float)) or isinstance(value, bool)
                        or value < 0 or value > 120000):
                    return 400, {"ok": False, "error": "invalid_client_timing_value"}
            if client_timing["kernel_backend"] not in ("native-c", "python-fallback"):
                return 400, {"ok": False, "error": "invalid_kernel_backend"}
            tls_connections = client_timing["tls_connections"]
            request_count = client_timing["http_requests_per_worker"]
            if (not isinstance(tls_connections, int) or isinstance(tls_connections, bool)
                    or tls_connections < 0 or tls_connections > 8):
                return 400, {"ok": False, "error": "invalid_tls_connection_count"}
            if (not isinstance(request_count, int) or isinstance(request_count, bool)
                    or request_count != 3):
                return 400, {"ok": False, "error": "worker_request_count_must_be_three"}

            worker_index = int(worker_id.rsplit("-", 1)[1])
            expected_row_start = worker_index * self.rows_per_worker
            expected_row_end = expected_row_start + self.rows_per_worker
            if row_start != expected_row_start:
                return 422, {"ok": False, "error": "wrong_row_start"}
            if not isinstance(partial_y, list) or len(partial_y) != self.rows_per_worker:
                return 422, {"ok": False, "error": "wrong_partial_result_length"}
            if any(not isinstance(value, int) or isinstance(value, bool) for value in partial_y):
                return 400, {"ok": False, "error": "partial_result_must_be_integers"}

            computed_result_hash = hashlib.sha256(compact_json(partial_y)).hexdigest()
            if not hmac.compare_digest(result_sha256, computed_result_hash):
                return 422, {"ok": False, "error": "result_checksum_mismatch"}
            if partial_y != self.expected_y[expected_row_start:expected_row_end]:
                return 422, {"ok": False, "error": "matvec_numerical_mismatch"}

            # Result and timing telemetry arrive together: one fewer HTTP round trip.
            self.worker_timings[worker_id] = dict(client_timing)
            self.results[worker_id] = {
                "worker_id": worker_id,
                "task_id": task_id,
                "payload_sha256": payload_sha256,
                "work_sha256": work_sha256,
                "result_sha256": result_sha256,
                "row_start": row_start,
                "row_end": expected_row_end,
                "partial_y": partial_y,
                "client_timing": client_timing,
                "completed_ns": time.perf_counter_ns(),
            }
            self.condition.notify_all()
            return 200, {
                "ok": True,
                "accepted": True,
                "completed": len(self.results),
                "expected": self.expected_workers,
            }

    def report(self) -> tuple[bool, dict]:
        with self.lock:
            complete = (
                len(self.registrations) == self.expected_workers
                and len(self.results) == self.expected_workers
                and len(self.worker_timings) == self.expected_workers
            )
            if not complete:
                return False, {
                    "ok": True,
                    "ready": False,
                    "registered": len(self.registrations),
                    "completed": len(self.results),
                    "expected": self.expected_workers,
                }

            registration_times = [v["registered_ns"] for v in self.registrations.values()]
            result_times = [v["completed_ns"] for v in self.results.values()]
            worker_timings = [
                {"worker_id": wid, **self.worker_timings[wid]}
                for wid in sorted(self.worker_timings)
            ]

            def timing_stats(key: str) -> dict:
                values = [float(item[key]) for item in worker_timings if key in item]
                if not values:
                    return {"min_ms": None, "mean_ms": None, "max_ms": None}
                return {
                    "min_ms": round(min(values), 3),
                    "mean_ms": round(sum(values) / len(values), 3),
                    "max_ms": round(max(values), 3),
                }

            reconstructed_y = [None] * self.total_rows
            for wid in sorted(self.results):
                item = self.results[wid]
                reconstructed_y[item["row_start"]:item["row_end"]] = item["partial_y"]
            matvec_correct = reconstructed_y == self.expected_y
            final_result_sha256 = hashlib.sha256(compact_json(reconstructed_y)).hexdigest()
            last_result_ns = max(result_times)
            report = {
                "ok": True,
                "ready": True,
                "protocol": "MFRC/1",
                "run_id": self.run_id,
                "expected_workers": self.expected_workers,
                "registered_workers": len(self.registrations),
                "completed_workers": len(self.results),
                "worker_ids": sorted(self.results),
                "worker_nodes": [
                    {
                        "worker_id": wid,
                        "role": self.registrations[wid]["worker_role"],
                        "cpu_count": self.registrations[wid]["cpu_count"],
                    }
                    for wid in sorted(self.registrations)
                ],
                "task_id": self.task_id,
                "matrix_shape": [self.total_rows, self.column_count],
                "vector_length": self.column_count,
                "rows_per_worker": self.rows_per_worker,
                "matrix_bytes_per_worker": self.matrix_bytes_per_worker,
                "vector_bytes_per_worker": len(self.vector_raw),
                "raw_binary_payload_bytes_per_worker": self.matrix_bytes_per_worker + len(self.vector_raw),
                "payload_precompute_ms": round(self.payload_precompute_ms, 3),
                "row_pattern_cache_bytes": self.row_pattern_cache_bytes,
                "worker_payload_cache_bytes": sum(len(payload) for _, payload in self.worker_tasks.values()),
                "all_payload_checksums_valid": all(
                    item["payload_sha256"] == self.expected_payload_hashes.get(wid)
                    for wid, item in self.results.items()
                ),
                "all_result_checksums_valid": all(
                    item["result_sha256"] == hashlib.sha256(compact_json(item["partial_y"])).hexdigest()
                    for item in self.results.values()
                ),
                "kernel_backends": sorted({
                    str(item["client_timing"].get("kernel_backend", "unknown"))
                    for item in self.results.values()
                }),
                "all_workers_used_native_kernel": all(
                    item["client_timing"].get("kernel_backend") == "native-c"
                    for item in self.results.values()
                ),
                "matvec": {
                    "operation": "INT8_MATVEC_V1",
                    "multiply_accumulates": self.total_rows * self.column_count,
                    "output_elements": len(reconstructed_y),
                    "distributed_equals_serial": matvec_correct,
                    "result_checksum_sha256": final_result_sha256,
                    "result_sum": sum(reconstructed_y),
                },
                "registration_spread_ms": round(
                    (max(registration_times) - min(registration_times)) / 1_000_000, 3
                ),
                "broadcast_to_last_ack_ms": round(
                    (last_result_ns - (self.broadcast_ns or self.started_ns)) / 1_000_000, 3
                ),
                "gateway_elapsed_ms": round(
                    (last_result_ns - self.started_ns) / 1_000_000, 3
                ),
                "worker_timing": {
                    "register_rtt": timing_stats("register_rtt_ms"),
                    "task_wait": timing_stats("task_wait_ms"),
                    "compute": timing_stats("compute_ms"),
                    "python_reference_compute": timing_stats("python_reference_compute_ms"),
                    "native_compute": timing_stats("native_compute_ms"),
                    "kernel_speedup_per_worker": timing_stats("kernel_speedup"),
                    "worker_pre_result": timing_stats("worker_pre_result_ms"),
                },
                "native_kernel_speedup": (
                    round(
                        sum(float(item["python_reference_compute_ms"]) for item in worker_timings)
                        / sum(float(item["native_compute_ms"]) for item in worker_timings),
                        3,
                    )
                    if sum(float(item.get("native_compute_ms", 0.0)) for item in worker_timings) > 0
                    else None
                ),
                "connection_stats": {
                    "tls_sessions_total": sum(item["tls_connections"] for item in self.worker_timings.values()),
                    "tls_sessions_per_worker_min": min(item["tls_connections"] for item in self.worker_timings.values()),
                    "tls_sessions_per_worker_max": max(item["tls_connections"] for item in self.worker_timings.values()),
                    "http_requests_per_worker": min(item["http_requests_per_worker"] for item in self.worker_timings.values()),
                },
                "transport_counters": {
                    "http_requests": self.http_requests,
                    "request_body_bytes": self.request_bytes,
                    "response_body_bytes": self.response_bytes,
                    "raw_binary_payload_bytes": self.binary_payload_bytes_sent,
                },
                "results": [
                    {
                        "worker_id": wid,
                        "row_start": self.results[wid]["row_start"],
                        "row_end": self.results[wid]["row_end"],
                        "result_sha256": self.results[wid]["result_sha256"],
                        "client_timing": self.worker_timings[wid],
                    }
                    for wid in sorted(self.results)
                ],
            }
            return True, report


class GitHubOIDCVerifier:
    """Fail-closed verifier for job-scoped GitHub Actions OIDC tokens."""

    ISSUER = "https://token.actions.githubusercontent.com"
    JWKS_URL = "https://token.actions.githubusercontent.com/.well-known/jwks"
    AUDIENCE = "mfrc-matrixflow"

    def __init__(self, repository: str, repository_id: str, ref: str,
                 workflow_ref: str, run_id: str, jwks_client=None):
        try:
            import jwt
        except ImportError as exc:
            raise RuntimeError("PyJWT[crypto] is required for OIDC verification") from exc
        self.jwt = jwt
        self.repository = repository
        self.repository_id = str(repository_id)
        self.ref = ref
        self.workflow_ref = workflow_ref
        self.run_id = str(run_id)
        self.jwks_client = jwks_client or jwt.PyJWKClient(self.JWKS_URL)

    def validate(self, token: str) -> bool:
        if not isinstance(token, str) or token.count(".") != 2:
            return False
        try:
            key = self.jwks_client.get_signing_key_from_jwt(token).key
            claims = self.jwt.decode(
                token, key, algorithms=["RS256"],
                audience=self.AUDIENCE, issuer=self.ISSUER,
                leeway=30,
                options={"require": ["exp", "iat", "nbf", "iss", "aud"]},
            )
        except Exception:
            return False
        return (
            claims.get("repository") == self.repository
            and str(claims.get("repository_id", "")) == self.repository_id
            and claims.get("ref") == self.ref
            and str(claims.get("run_id", "")) == self.run_id
            and claims.get("workflow_ref") == self.workflow_ref
            and claims.get("runner_environment") == "github-hosted"
            and claims.get("event_name") in ("push", "workflow_dispatch")
        )


def make_handler(state: ClusterState):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = "MatrixFlowClusterGateway/1.0"

        def send_json(self, status: int, payload: dict, request_bytes: int = 0) -> None:
            body = compact_json(payload)
            state.add_request_metrics(request_bytes, len(body))
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def send_bytes(self, status: int, body: bytes, content_type: str,
                       request_bytes: int = 0, binary_payload_bytes: int = 0) -> None:
            state.add_request_metrics(request_bytes, len(body), binary_payload_bytes)
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def authorized(self) -> bool:
            header = self.headers.get("Authorization", "")
            prefix = "Bearer "
            if not header.startswith(prefix):
                return False
            return state.oidc_verifier.validate(header[len(prefix):])

        def read_json(self) -> tuple[dict | None, int]:
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                return None, 0
            if length <= 0 or length > MAX_REQUEST_BYTES:
                return None, 0
            raw = self.rfile.read(length)
            try:
                obj = json.loads(raw)
            except (json.JSONDecodeError, UnicodeDecodeError):
                return None, len(raw)
            return (obj if isinstance(obj, dict) else None), len(raw)

        def do_GET(self) -> None:
            parsed = urlsplit(self.path)
            if parsed.path == "/health":
                self.send_json(200, {"ok": True, "service": "matrixflow-cluster-gateway"})
                return
            if not self.authorized():
                self.send_json(401, {"ok": False, "error": "unauthorized"})
                return
            if parsed.path == "/v1/poll":
                query = parse_qs(parsed.query)
                worker_id = query.get("worker_id", [""])[0]
                wait = query.get("wait", ["20"])[0]
                try:
                    wait_seconds = float(wait)
                except ValueError:
                    wait_seconds = 20.0
                status, payload = state.poll(worker_id, wait_seconds)
                self.send_json(status, payload)
                return
            if parsed.path == "/v1/poll-binary":
                query = parse_qs(parsed.query)
                worker_id = query.get("worker_id", [""])[0]
                wait = query.get("wait", ["20"])[0]
                try:
                    wait_seconds = float(wait)
                except ValueError:
                    wait_seconds = 20.0
                status, metadata, raw_payload = state.poll_binary(worker_id, wait_seconds)
                if status != 200 or raw_payload is None:
                    self.send_json(status, metadata)
                    return
                header_bytes = compact_json(metadata)
                frame = b"MFR1" + len(header_bytes).to_bytes(4, "big") + header_bytes + raw_payload
                self.send_bytes(
                    200, frame, "application/vnd.matrixflow.frame",
                    binary_payload_bytes=len(raw_payload),
                )
                return
            if parsed.path == "/v1/report":
                complete, payload = state.report()
                self.send_json(200 if complete else 202, payload)
                return
            self.send_json(404, {"ok": False, "error": "not_found"})

        def do_POST(self) -> None:
            if not self.authorized():
                self.send_json(401, {"ok": False, "error": "unauthorized"})
                return
            data, request_bytes = self.read_json()
            if data is None:
                self.send_json(400, {"ok": False, "error": "invalid_or_oversized_json"}, request_bytes)
                return
            parsed = urlsplit(self.path)
            if parsed.path == "/v1/register":
                worker_id = data.get("worker_id")
                cpu_count = data.get("cpu_count")
                worker_role = data.get("worker_role", "remote")
                if (not isinstance(worker_id, str) or not isinstance(cpu_count, int)
                        or not isinstance(worker_role, str)):
                    self.send_json(400, {"ok": False, "error": "worker_registration_fields_required"}, request_bytes)
                    return
                status, payload = state.register(worker_id, cpu_count, worker_role)
                self.send_json(status, payload, request_bytes)
                return
            if parsed.path == "/v1/result":
                fields = (
                    "worker_id", "task_id", "payload_sha256", "work_sha256",
                    "client_timing", "row_start", "partial_y", "result_sha256",
                )
                if any(key not in data for key in fields):
                    self.send_json(400, {"ok": False, "error": "missing_result_field"}, request_bytes)
                    return
                if not isinstance(data["row_start"], int) or not isinstance(data["partial_y"], list):
                    self.send_json(400, {"ok": False, "error": "invalid_result_shape"}, request_bytes)
                    return
                status, payload = state.add_result(
                    str(data["worker_id"]), str(data["task_id"]),
                    str(data["payload_sha256"]), str(data["work_sha256"]),
                    data["client_timing"], data["row_start"], data["partial_y"],
                    str(data["result_sha256"]),
                )
                self.send_json(status, payload, request_bytes)
                return
            self.send_json(404, {"ok": False, "error": "not_found"}, request_bytes)

        def log_message(self, _format: str, *_args) -> None:
            # Avoid logging authorization headers or request paths.
            return

    return Handler


class ClusterGatewayServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address, run_id: str, repository: str,
                 repository_id: str, ref: str, workflow_ref: str,
                 expected_workers: int = 8, payload_bytes: int = 8192,
                 oidc_verifier=None):
        verifier = oidc_verifier or GitHubOIDCVerifier(
            repository, repository_id, ref, workflow_ref, run_id
        )
        self.state = ClusterState(run_id, verifier, expected_workers, payload_bytes)
        super().__init__(address, make_handler(self.state))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--repository", required=True)
    parser.add_argument("--repository-id", required=True)
    parser.add_argument("--ref", required=True)
    parser.add_argument("--workflow-ref", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--payload-bytes", type=int, default=8192)
    args = parser.parse_args()

    server = ClusterGatewayServer(
        (args.host, args.port), args.run_id, args.repository,
        args.repository_id, args.ref, args.workflow_ref,
        expected_workers=args.workers, payload_bytes=args.payload_bytes,
    )
    print(
        f"CLUSTER_GATEWAY_READY host={args.host} port={args.port} "
        f"workers={args.workers} payload_bytes={args.payload_bytes}",
        flush=True,
    )
    try:
        server.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

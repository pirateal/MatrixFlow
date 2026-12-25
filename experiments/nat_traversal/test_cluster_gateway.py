#!/usr/bin/env python3
"""Local concurrency/self-test for the MatrixFlow cluster gateway."""
from __future__ import annotations

import hashlib
import http.client
import json
import threading
import time
import unittest

from cluster_gateway import ClusterGatewayServer, ClusterState


class StaticOIDCVerifier:
    def validate(self, token: str) -> bool:
        return token == "local-self-test-token"


class GatewayEightWorkerTest(unittest.TestCase):
    def test_precomputed_modulo31_rows_match_direct_formula(self):
        state = ClusterState("row-pattern-test", StaticOIDCVerifier(), 8, 8192)
        self.assertEqual(len(state.row_patterns), 31)
        self.assertEqual(state.row_pattern_cache_bytes, 31 * 1024)
        self.assertEqual(len(state.worker_tasks), 8)
        for worker_id in ("worker-0", "worker-3", "worker-7"):
            metadata, payload = state.worker_tasks[worker_id]
            row_start = metadata["row_start"]
            row_count = metadata["row_count"]
            cols = metadata["column_count"]
            expected_matrix = bytes(
                (((row * 17 + col * 13) % 31) - 15) & 0xFF
                for row in range(row_start, row_start + row_count)
                for col in range(cols)
            )
            actual_matrix = payload[:metadata["matrix_payload_bytes"]]
            self.assertEqual(actual_matrix, expected_matrix)
            self.assertEqual(
                hashlib.sha256(payload).hexdigest(),
                metadata["payload_sha256"],
            )
        self.assertGreaterEqual(state.payload_precompute_ms, 0.0)

    def test_invalid_oidc_bearer_is_rejected(self):
        server = ClusterGatewayServer(
            ("127.0.0.1", 0), "auth-self-test",
            "local/MatrixFlow", "0", "refs/heads/test",
            "local/MatrixFlow/.github/workflows/test.yml@refs/heads/test",
            expected_workers=1, payload_bytes=1024,
            oidc_verifier=StaticOIDCVerifier(),
        )
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            conn = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=5)
            conn.request("GET", "/v1/report", headers={"Authorization": "Bearer invalid-token"})
            response = conn.getresponse()
            response.read()
            self.assertEqual(response.status, 401)
            conn.close()
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_eight_workers_register_receive_broadcast_and_return(self):
        token = "local-self-test-token"
        server = ClusterGatewayServer(
            ("127.0.0.1", 0), "local-self-test",
            "local/MatrixFlow", "0", "refs/heads/test",
            "local/MatrixFlow/.github/workflows/test.yml@refs/heads/test",
            expected_workers=8, payload_bytes=8192,
            oidc_verifier=StaticOIDCVerifier(),
        )
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        thread.start()
        port = server.server_address[1]
        failures = []
        barrier = threading.Barrier(8)

        def request_raw(method, path, data=None, conn=None):
            owned = conn is None
            if owned:
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
            body = json.dumps(data).encode() if data is not None else None
            headers = {"Authorization": f"Bearer {token}", "Connection": "keep-alive"}
            if body is not None:
                headers["Content-Type"] = "application/json"
            conn.request(method, path, body=body, headers=headers)
            response = conn.getresponse()
            raw = response.read()
            result = (response.status, raw)
            if owned:
                conn.close()
            return result

        def request(method, path, data=None, conn=None):
            status, raw = request_raw(method, path, data, conn)
            return status, json.loads(raw)

        def run_worker(index):
            worker_id = f"worker-{index}"
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
            try:
                barrier.wait(timeout=5)
                status, reg = request("POST", "/v1/register", {"worker_id": worker_id, "cpu_count": 1}, conn=conn)
                self.assertIsNotNone(conn.sock, "connection should remain open after register")
                self.assertEqual(status, 200, reg)
                self.assertEqual(reg["registered"] >= 1, True)
                status, frame = request_raw(
                    "GET", f"/v1/poll-binary?worker_id={worker_id}&wait=15", conn=conn
                )
                self.assertEqual(status, 200)
                self.assertEqual(frame[:4], b"MFR1")
                header_size = int.from_bytes(frame[4:8], "big")
                task = json.loads(frame[8:8 + header_size])
                payload = frame[8 + header_size:]
                self.assertEqual(task["payload_encoding"], "raw-signed-int8")
                self.assertEqual(len(payload), task["payload_bytes"])
                checksum = hashlib.sha256(payload).hexdigest()
                self.assertEqual(checksum, task["payload_sha256"])
                matrix_bytes = task["matrix_payload_bytes"]
                columns = task["column_count"]
                rows = task["row_count"]
                matrix_raw, vector_raw = payload[:matrix_bytes], payload[matrix_bytes:]
                to_signed = lambda raw: [x if x < 128 else x - 256 for x in raw]
                matrix_values = to_signed(matrix_raw)
                vector_values = to_signed(vector_raw)
                partial_y = []
                for row in range(rows):
                    partial_y.append(sum(
                        matrix_values[row * columns + col] * vector_values[col]
                        for col in range(columns)
                    ))
                result_raw = json.dumps(partial_y, separators=(",", ":")).encode()
                result_hash = hashlib.sha256(result_raw).hexdigest()
                work = hashlib.sha256(payload + result_raw).hexdigest()
                status, ack = request("POST", "/v1/result", {
                    "worker_id": worker_id,
                    "task_id": task["task_id"],
                    "payload_sha256": checksum,
                    "work_sha256": work,
                    "client_timing": {
                        "register_rtt_ms": 1.0,
                        "task_wait_ms": 1.0,
                        "compute_ms": 0.1,
                        "python_reference_compute_ms": 0.1,
                        "native_compute_ms": 0.0,
                        "kernel_speedup": 1.0,
                        "kernel_backend": "python-fallback",
                        "worker_pre_result_ms": 2.5,
                        "tls_connections": 0,
                        "http_requests_per_worker": 3,
                    },
                    "row_start": task["row_start"],
                    "partial_y": partial_y,
                    "result_sha256": result_hash,
                }, conn=conn)
                self.assertEqual(status, 200, ack)
                self.assertTrue(ack["accepted"])
            except Exception as exc:
                failures.append((worker_id, repr(exc)))
            finally:
                conn.close()

        workers = [threading.Thread(target=run_worker, args=(i,)) for i in range(8)]
        started = time.perf_counter()
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join(timeout=20)
        elapsed = time.perf_counter() - started
        try:
            self.assertFalse(any(worker.is_alive() for worker in workers), "worker thread timeout")
            self.assertEqual(failures, [])
            complete, report = server.state.report()
            self.assertTrue(complete, report)
            self.assertEqual(report["registered_workers"], 8)
            self.assertEqual(report["completed_workers"], 8)
            self.assertTrue(report["all_payload_checksums_valid"])
            self.assertTrue(report["all_result_checksums_valid"])
            self.assertTrue(report["matvec"]["distributed_equals_serial"])
            self.assertEqual(report["matvec"]["multiply_accumulates"], 64 * 1024)
            self.assertEqual(report["matvec"]["output_elements"], 64)
            self.assertEqual(report["transport_counters"]["http_requests"], 24)
            self.assertEqual(report["connection_stats"]["tls_sessions_total"], 0)
            self.assertEqual(report["connection_stats"]["tls_sessions_per_worker_max"], 0)
            print(json.dumps({
                "LOCAL_EIGHT_WORKER_SELFTEST": "PASS",
                "THREAD_WALL_MS": round(elapsed * 1000, 3),
                "REGISTERED": report["registered_workers"],
                "COMPLETED": report["completed_workers"],
                "HTTP_REQUESTS": report["transport_counters"]["http_requests"],
                "MATRIX_SHAPE": report["matrix_shape"],
                "MACS": report["matvec"]["multiply_accumulates"],
                "MATVEC_CORRECT": report["matvec"]["distributed_equals_serial"],
                "MATRIX_BYTES_PER_WORKER": report["matrix_bytes_per_worker"],
            }, indent=2))
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)


if __name__ == "__main__":
    unittest.main(verbosity=2)

#!/usr/bin/env python3
"""HTTP integration tests for the authenticated MatrixFlow durable task API."""
from __future__ import annotations

import hashlib
import http.client
import json
import tempfile
import threading
import unittest
from pathlib import Path

from controller import ControllerState, NetworkControllerServer, load_compute_config
from protocol import decode_frame, encode_frame

ADMIN_TOKEN = "local-admin-token-for-matrixflow-task-api"
WORKER_TOKEN = "local-worker-token-for-matrixflow-task-api"
OTHER_TOKEN = "local-other-token-for-matrixflow-task-api"


class DurableTaskControllerApiTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.database = Path(self.temp_dir.name) / "tasks.sqlite3"
        from durable_task_queue import DurableTaskQueue

        self.queue = DurableTaskQueue(self.database, max_payload_bytes=64 * 1024)
        users = {
            "admin": {"token": ADMIN_TOKEN, "allow": [], "admin": True},
            "worker-a": {"token": WORKER_TOKEN, "allow": []},
            "observer": {"token": OTHER_TOKEN, "allow": []},
        }
        state = ControllerState(
            users,
            task_queue=self.queue,
            task_workers={"worker-a"},
        )
        self.server = NetworkControllerServer(("127.0.0.1", 0), state)
        self.thread = threading.Thread(
            target=self.server.serve_forever,
            kwargs={"poll_interval": 0.02},
            daemon=True,
        )
        self.thread.start()
        self.port = self.server.server_address[1]

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)
        self.temp_dir.cleanup()

    def request(
        self,
        token: str,
        method: str,
        path: str,
        body: bytes | None = None,
        content_type: str = "application/json",
    ) -> tuple[int, bytes]:
        connection = http.client.HTTPConnection(
            "127.0.0.1", self.port, timeout=10
        )
        headers = {"Authorization": f"Bearer {token}"}
        if body is not None:
            headers["Content-Type"] = content_type
            headers["Content-Length"] = str(len(body))
        connection.request(method, path, body=body, headers=headers)
        response = connection.getresponse()
        raw = response.read()
        status = response.status
        connection.close()
        return status, raw

    def submit(self, task_id: str, payload: bytes) -> tuple[int, bytes]:
        frame = encode_frame(
            {
                "task_id": task_id,
                "queue_name": "cpu",
                "task_type": "matrixflow.test.sha256",
                "max_attempts": 2,
            },
            payload,
            64 * 1024,
        )
        return self.request(
            ADMIN_TOKEN,
            "POST",
            "/v1/tasks",
            frame,
            "application/vnd.matrixflow.frame",
        )

    def claim(self, lease_seconds: float = 60) -> tuple[int, dict, bytes]:
        raw = json.dumps(
            {"queue_name": "cpu", "lease_seconds": lease_seconds}
        ).encode()
        status, frame = self.request(
            WORKER_TOKEN, "POST", "/v1/tasks/claim", raw
        )
        if status != 200:
            return status, {}, frame
        metadata, payload = decode_frame(frame, 64 * 1024)
        return status, metadata, payload

    def test_admin_worker_task_round_trip_persists_binary_result(self) -> None:
        task_payload = bytes((index * 37 + 9) & 0xFF for index in range(12 * 1024))
        result_payload = hashlib.sha256(task_payload).digest()

        status, raw = self.submit("roundtrip-01", task_payload)
        self.assertEqual(status, 202, raw)
        self.assertTrue(json.loads(raw)["queued"])
        self.assertEqual(
            json.loads(raw)["payload_sha256"],
            hashlib.sha256(task_payload).hexdigest(),
        )

        status, metadata, received = self.claim()
        self.assertEqual(status, 200)
        self.assertEqual(metadata["task_id"], "roundtrip-01")
        self.assertEqual(metadata["task_type"], "matrixflow.test.sha256")
        self.assertEqual(metadata["attempts"], 1)
        self.assertEqual(received, task_payload)
        self.assertEqual(
            metadata["payload_sha256"],
            hashlib.sha256(received).hexdigest(),
        )

        heartbeat = json.dumps(
            {
                "task_id": metadata["task_id"],
                "lease_token": metadata["lease_token"],
                "lease_seconds": 90,
            }
        ).encode()
        status, raw = self.request(
            WORKER_TOKEN, "POST", "/v1/tasks/heartbeat", heartbeat
        )
        self.assertEqual(status, 200, raw)
        self.assertTrue(json.loads(raw)["ok"])

        completion = encode_frame(
            {
                "task_id": metadata["task_id"],
                "lease_token": metadata["lease_token"],
            },
            result_payload,
            64 * 1024,
        )
        status, raw = self.request(
            WORKER_TOKEN,
            "POST",
            "/v1/tasks/complete",
            completion,
            "application/vnd.matrixflow.frame",
        )
        self.assertEqual(status, 200, raw)
        self.assertTrue(json.loads(raw)["completed"])

        status, raw = self.request(
            ADMIN_TOKEN, "GET", "/v1/tasks/roundtrip-01"
        )
        self.assertEqual(status, 200, raw)
        task_status = json.loads(raw)["task"]
        self.assertEqual(task_status["status"], "succeeded")
        self.assertEqual(task_status["completed_by"], "worker-a")
        self.assertNotIn("lease_token", task_status)
        self.assertNotIn("payload", task_status)
        self.assertNotIn("result", task_status)
        self.assertEqual(
            task_status["result_sha256"],
            hashlib.sha256(result_payload).hexdigest(),
        )

        status, result_frame = self.request(
            ADMIN_TOKEN, "GET", "/v1/tasks/result/roundtrip-01"
        )
        self.assertEqual(status, 200)
        result_metadata, downloaded_result = decode_frame(result_frame, 64 * 1024)
        self.assertEqual(downloaded_result, result_payload)
        self.assertEqual(
            result_metadata["result_sha256"],
            hashlib.sha256(result_payload).hexdigest(),
        )

        status, raw = self.request(ADMIN_TOKEN, "GET", "/v1/tasks/stats")
        self.assertEqual(status, 200, raw)
        stats = json.loads(raw)
        self.assertEqual(stats["total"], 1)
        self.assertEqual(stats["succeeded"], 1)

    def test_only_admin_can_submit_or_read_task_results(self) -> None:
        frame = encode_frame(
            {"task_id": "role-test", "queue_name": "cpu"},
            b"work",
            64 * 1024,
        )
        status, raw = self.request(
            WORKER_TOKEN, "POST", "/v1/tasks", frame,
            "application/vnd.matrixflow.frame",
        )
        self.assertEqual(status, 403)
        self.assertEqual(json.loads(raw)["error"], "compute_submitter_required")

        status, raw = self.request(
            WORKER_TOKEN, "GET", "/v1/tasks/stats"
        )
        self.assertEqual(status, 403)
        self.assertEqual(json.loads(raw)["error"], "compute_admin_required")

    def test_only_configured_worker_can_claim_or_complete(self) -> None:
        self.submit("worker-role", b"work")

        status, raw = self.request(
            OTHER_TOKEN,
            "POST",
            "/v1/tasks/claim",
            json.dumps({"queue_name": "cpu"}).encode(),
        )
        self.assertEqual(status, 403)
        self.assertEqual(json.loads(raw)["error"], "compute_worker_required")

        status, metadata, payload = self.claim()
        self.assertEqual(status, 200)
        completion = encode_frame(
            {
                "task_id": metadata["task_id"],
                "lease_token": metadata["lease_token"],
            },
            b"forged-result",
            64 * 1024,
        )
        status, raw = self.request(
            OTHER_TOKEN,
            "POST",
            "/v1/tasks/complete",
            completion,
            "application/vnd.matrixflow.frame",
        )
        self.assertEqual(status, 403)
        self.assertEqual(json.loads(raw)["error"], "compute_worker_required")

        # The authorized worker can still complete with the current fencing token.
        status, raw = self.request(
            WORKER_TOKEN,
            "POST",
            "/v1/tasks/complete",
            completion,
            "application/vnd.matrixflow.frame",
        )
        self.assertEqual(status, 200, raw)
        self.assertTrue(json.loads(raw)["completed"])

    def test_duplicate_submission_is_idempotent_but_conflicting_reuse_is_rejected(self) -> None:
        status, first = self.submit("dedupe-01", b"same")
        self.assertEqual(status, 202)
        status, duplicate = self.submit("dedupe-01", b"same")
        self.assertEqual(status, 200)
        self.assertTrue(json.loads(duplicate)["created"] is False)

        status, conflict = self.submit("dedupe-01", b"different")
        self.assertEqual(status, 409)
        self.assertEqual(json.loads(conflict)["error"], "task_id_conflict")

    def test_stale_lease_token_cannot_complete_after_expiry_and_reclaim(self) -> None:
        self.submit("lease-fence", b"work")
        status, old_metadata, _ = self.claim(lease_seconds=0.05)
        self.assertEqual(status, 200)

        import time
        time.sleep(0.12)

        status, new_metadata, _ = self.claim(lease_seconds=30)
        self.assertEqual(status, 200)
        self.assertNotEqual(
            old_metadata["lease_token"], new_metadata["lease_token"]
        )

        stale = encode_frame(
            {
                "task_id": "lease-fence",
                "lease_token": old_metadata["lease_token"],
            },
            b"stale-result",
            64 * 1024,
        )
        status, raw = self.request(
            WORKER_TOKEN, "POST", "/v1/tasks/complete", stale,
            "application/vnd.matrixflow.frame",
        )
        self.assertEqual(status, 409)
        self.assertEqual(json.loads(raw)["error"], "task_lease_lost")

        current = encode_frame(
            {
                "task_id": "lease-fence",
                "lease_token": new_metadata["lease_token"],
            },
            b"current-result",
            64 * 1024,
        )
        status, raw = self.request(
            WORKER_TOKEN, "POST", "/v1/tasks/complete", current,
            "application/vnd.matrixflow.frame",
        )
        self.assertEqual(status, 200, raw)

    def test_empty_claim_returns_http_204(self) -> None:
        status, raw = self.request(
            WORKER_TOKEN,
            "POST",
            "/v1/tasks/claim",
            json.dumps({"queue_name": "cpu"}).encode(),
        )
        self.assertEqual(status, 204)
        self.assertEqual(raw, b"")

    def test_task_queue_disabled_does_not_change_existing_mfc1_api(self) -> None:
        users = {"admin": {"token": ADMIN_TOKEN, "admin": True, "allow": []}}
        state = ControllerState(users)
        server = NetworkControllerServer(("127.0.0.1", 0), state)
        thread = threading.Thread(
            target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
        )
        thread.start()
        port = server.server_address[1]
        try:
            connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            connection.request(
                "POST",
                "/v1/tasks/claim",
                body=b"{}",
                headers={
                    "Authorization": f"Bearer {ADMIN_TOKEN}",
                    "Content-Length": "2",
                    "Content-Type": "application/json",
                },
            )
            response = connection.getresponse()
            raw = response.read()
            connection.close()
            self.assertEqual(response.status, 503)
            self.assertEqual(
                json.loads(raw)["error"], "compute_queue_disabled"
            )
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)


    def test_admin_releases_phase_gate_and_workers_acknowledge(self) -> None:
        status, raw = self.request(
            ADMIN_TOKEN, "POST", "/v1/compute/gates/phase-one",
            json.dumps({"state": "released"}).encode(),
        )
        self.assertEqual(status, 200, raw)
        self.assertEqual(json.loads(raw)["state"], "released")

        status, raw = self.request(WORKER_TOKEN, "GET", "/v1/compute/gates/phase-one")
        self.assertEqual(status, 200, raw)
        self.assertEqual(json.loads(raw)["state"], "released")

        status, raw = self.request(
            WORKER_TOKEN, "POST", "/v1/compute/gates/phase-one/ack",
            json.dumps({"value": "ready"}).encode(),
        )
        self.assertEqual(status, 200, raw)
        self.assertEqual(json.loads(raw)["worker_id"], "worker-a")

        status, raw = self.request(
            ADMIN_TOKEN, "GET", "/v1/compute/gates/phase-one"
        )
        self.assertEqual(status, 200, raw)
        gate = json.loads(raw)
        self.assertEqual(gate["acknowledgements"]["worker-a"]["value"], "ready")

    def test_workers_cannot_release_gates_or_ack_as_another_identity(self) -> None:
        status, raw = self.request(
            WORKER_TOKEN, "POST", "/v1/compute/gates/phase-two",
            json.dumps({"state": "released"}).encode(),
        )
        self.assertEqual(status, 403)
        self.assertEqual(json.loads(raw)["error"], "compute_admin_required")

        status, raw = self.request(
            OTHER_TOKEN, "POST", "/v1/compute/gates/phase-two/ack",
            json.dumps({"value": "ready"}).encode(),
        )
        self.assertEqual(status, 403)
        self.assertEqual(json.loads(raw)["error"], "compute_worker_required")

    def test_gates_are_disabled_when_compute_queue_is_disabled(self) -> None:
        users = {"admin": {"token": ADMIN_TOKEN, "admin": True, "allow": []}}
        state = ControllerState(users)
        server = NetworkControllerServer(("127.0.0.1", 0), state)
        thread = threading.Thread(
            target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
        )
        thread.start()
        port = server.server_address[1]
        try:
            connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            body = json.dumps({"state": "released"}).encode()
            connection.request(
                "POST",
                "/v1/compute/gates/phase-one",
                body=body,
                headers={
                    "Authorization": f"Bearer {ADMIN_TOKEN}",
                    "Content-Length": str(len(body)),
                    "Content-Type": "application/json",
                },
            )
            response = connection.getresponse()
            raw = response.read()
            connection.close()
            self.assertEqual(response.status, 503)
            self.assertEqual(json.loads(raw)["error"], "compute_queue_disabled")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_compute_config_uses_database_relative_to_config_file(self) -> None:
        config_path = Path(self.temp_dir.name) / "controller.json"
        config_path.write_text(
            json.dumps(
                {
                    "compute": {
                        "enabled": True,
                        "database_path": "state/tasks.sqlite3",
                        "workers": ["worker-a"],
                        "max_payload_bytes": 16384,
                    }
                }
            ),
            encoding="utf-8",
        )
        users = {
            "admin": {"token": ADMIN_TOKEN, "admin": True},
            "worker-a": {"token": WORKER_TOKEN},
        }
        queue, workers = load_compute_config(str(config_path), users)
        self.assertIsNotNone(queue)
        self.assertEqual(workers, {"worker-a"})
        assert queue is not None
        self.assertEqual(
            queue.database_path,
            (Path(self.temp_dir.name) / "state" / "tasks.sqlite3").resolve(),
        )
        self.assertEqual(queue.max_payload_bytes, 16384)


if __name__ == "__main__":
    unittest.main(verbosity=2)

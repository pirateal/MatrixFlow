#!/usr/bin/env python3
"""Tests for MatrixFlow's SQLite durable compute-task queue."""
from __future__ import annotations

import hashlib
import tempfile
import threading
import unittest
from pathlib import Path

from durable_task_queue import (
    DurableTaskQueue,
    TaskConflictError,
    TaskLeaseError,
)


class DurableTaskQueueTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.database = Path(self.temp_dir.name) / "matrixflow-tasks.sqlite3"
        self.queue = DurableTaskQueue(self.database)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_task_survives_queue_object_restart_and_result_is_verified(self) -> None:
        payload = b"matrixflow matrix tile payload"
        queued = self.queue.enqueue("task-restart", payload, now=100.0)
        self.assertTrue(queued["created"])

        # A new queue instance represents a restarted controller process.
        restarted = DurableTaskQueue(self.database)
        lease = restarted.claim("worker-a", lease_seconds=30, now=101.0)
        self.assertIsNotNone(lease)
        assert lease is not None
        self.assertEqual(lease["payload"], payload)
        self.assertEqual(lease["payload_sha256"], hashlib.sha256(payload).hexdigest())

        result = b"partial result from worker-a"
        completed = restarted.complete(
            "task-restart", "worker-a", lease["lease_token"], result, now=102.0
        )
        self.assertTrue(completed["completed"])
        state = self.queue.get("task-restart")
        self.assertIsNotNone(state)
        assert state is not None
        self.assertEqual(state["status"], "succeeded")
        self.assertEqual(state["result"], result)
        self.assertEqual(state["result_sha256"], hashlib.sha256(result).hexdigest())
        self.assertNotIn("lease_token", state)

    def test_identical_enqueue_is_idempotent_and_conflicting_reuse_is_rejected(self) -> None:
        first = self.queue.enqueue("task-idem", b"same", now=1.0)
        duplicate = self.queue.enqueue("task-idem", b"same", now=2.0)
        self.assertTrue(first["created"])
        self.assertFalse(duplicate["created"])
        with self.assertRaises(TaskConflictError):
            self.queue.enqueue("task-idem", b"different", now=3.0)
        self.assertEqual(self.queue.stats()["queued"], 1)

    def test_only_one_of_two_concurrent_workers_claims_a_task(self) -> None:
        self.queue.enqueue("task-race", b"one task", now=1.0)
        other_queue = DurableTaskQueue(self.database)
        gate = threading.Barrier(2)
        results: dict[str, dict | None] = {}
        errors: list[BaseException] = []

        def claim(worker_id: str, queue: DurableTaskQueue) -> None:
            try:
                gate.wait(timeout=5)
                results[worker_id] = queue.claim(worker_id, now=2.0)
            except BaseException as exc:  # surface thread failures to unittest
                errors.append(exc)

        threads = [
            threading.Thread(target=claim, args=("worker-a", self.queue)),
            threading.Thread(target=claim, args=("worker-b", other_queue)),
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=10)

        self.assertFalse(any(thread.is_alive() for thread in threads))
        self.assertEqual(errors, [])
        self.assertEqual(sum(value is not None for value in results.values()), 1)
        self.assertEqual(self.queue.stats()["leased"], 1)

    def test_heartbeat_prevents_reclaim_until_extended_lease_expires(self) -> None:
        self.queue.enqueue("task-heartbeat", b"work", now=100.0)
        lease = self.queue.claim("worker-a", lease_seconds=5, now=100.0)
        assert lease is not None
        expiry = self.queue.heartbeat(
            "task-heartbeat", "worker-a", lease["lease_token"],
            lease_seconds=20, now=104.0,
        )
        self.assertEqual(expiry, 124.0)
        self.assertIsNone(self.queue.claim("worker-b", now=110.0))
        done = self.queue.complete(
            "task-heartbeat", "worker-a", lease["lease_token"], b"done", now=120.0
        )
        self.assertTrue(done["completed"])

    def test_expired_lease_is_reclaimed_and_old_worker_is_fenced_out(self) -> None:
        self.queue.enqueue("task-fence", b"work", max_attempts=2, now=10.0)
        old_lease = self.queue.claim("worker-old", lease_seconds=5, now=10.0)
        assert old_lease is not None

        new_lease = self.queue.claim("worker-new", lease_seconds=5, now=16.0)
        assert new_lease is not None
        self.assertEqual(new_lease["task_id"], "task-fence")
        self.assertEqual(new_lease["attempts"], 2)
        self.assertNotEqual(new_lease["lease_token"], old_lease["lease_token"])
        with self.assertRaises(TaskLeaseError):
            self.queue.complete(
                "task-fence", "worker-old", old_lease["lease_token"], b"stale", now=17.0
            )

        recovered = self.queue.recover_expired_leases(now=22.0)
        self.assertEqual(recovered, {"requeued": 0, "failed": 1})
        state = self.queue.get("task-fence")
        assert state is not None
        self.assertEqual(state["status"], "failed")
        self.assertEqual(self.queue.stats()["failed"], 1)

    def test_worker_failure_requeues_until_attempt_limit(self) -> None:
        self.queue.enqueue("task-retry", b"work", max_attempts=2, now=1.0)
        first = self.queue.claim("worker-a", now=1.0)
        assert first is not None
        self.assertEqual(
            self.queue.fail(
                "task-retry", "worker-a", first["lease_token"], "temporary error", now=2.0
            ),
            "queued",
        )

        second = self.queue.claim("worker-b", now=3.0)
        assert second is not None
        self.assertEqual(second["attempts"], 2)
        self.assertEqual(
            self.queue.fail(
                "task-retry", "worker-b", second["lease_token"], "second error", now=4.0
            ),
            "failed",
        )
        state = self.queue.get("task-retry")
        assert state is not None
        self.assertEqual(state["status"], "failed")
        self.assertEqual(state["last_error"], "second error")

    def test_not_yet_available_task_is_not_claimed(self) -> None:
        self.queue.enqueue("task-delay", b"later", available_at=30.0, now=1.0)
        self.assertIsNone(self.queue.claim("worker-a", now=29.0))
        lease = self.queue.claim("worker-a", now=30.0)
        self.assertIsNotNone(lease)

    def test_payload_and_identifier_limits_are_enforced(self) -> None:
        tiny = DurableTaskQueue(
            Path(self.temp_dir.name) / "tiny.sqlite3", max_payload_bytes=4
        )
        with self.assertRaises(ValueError):
            tiny.enqueue("too-large", b"12345")
        with self.assertRaises(ValueError):
            tiny.enqueue("not a safe id", b"x")
        with self.assertRaises(TypeError):
            tiny.enqueue("not-bytes", "text")  # type: ignore[arg-type]

    def test_stats_are_scoped_to_queue(self) -> None:
        self.queue.enqueue("default-1", b"a", queue_name="default")
        self.queue.enqueue("gpu-1", b"b", queue_name="gpu")
        self.assertEqual(self.queue.stats()["total"], 2)
        self.assertEqual(self.queue.stats(queue_name="gpu")["queued"], 1)
        self.assertEqual(self.queue.stats(queue_name="cpu")["total"], 0)


if __name__ == "__main__":
    unittest.main()

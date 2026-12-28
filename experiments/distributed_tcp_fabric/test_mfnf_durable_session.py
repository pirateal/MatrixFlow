"""Local tests for durable tile messages over the MFNF worker-session protocol."""
import base64
import hashlib
import socket
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "experiments" / "network_controller"))

from durable_task_queue import DurableTaskQueue, TaskLeaseError
from mfnf_tile_envelope import TileEnvelope
from mfnf_two_worker_tile import pack_i4
from mfnf_durable_task_bridge import enqueue_tile, verify_completed_tile
from mfnf_durable_session import (
    DurableSessionError, task_record_from_lease, compute_task_record,
    commit_result_record, execute_worker_session_message,
    commit_worker_session_result,
)
from mfnf_worker_session import send_record, recv_record


class DurableSessionBridgeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.queue = DurableTaskQueue(Path(self.tmp.name) / "tasks.sqlite")
        self.env = TileEnvelope(
            session_id="session-1", task_id="tile-remote-1",
            source_worker="worker-a", destination_worker="worker-b",
            sequence=7, tensor_id="tensor-1", tile_index=(0, 0, 0),
            dtype="int4", shape=(2, 2, 2),
            payload=pack_i4((1, 2, 3, 4, 5, 6, 7, 7)),
        )
        enqueue_tile(self.queue, self.env, now=100.0)

    def tearDown(self):
        self.tmp.cleanup()

    def test_worker_session_task_result_and_coordinator_commit(self):
        lease = self.queue.claim("worker-b", queue_name="worker-b",
                                 lease_seconds=30, now=101.0)
        task = task_record_from_lease(lease, "worker-b")
        left, right = socket.socketpair()
        try:
            send_record(left, task)
            received_task = recv_record(right)
            worker_result = compute_task_record(received_task, "worker-b")
            send_record(right, worker_result)
            received_result = recv_record(left)
        finally:
            left.close()
            right.close()

        committed = commit_result_record(
            self.queue, lease, "worker-b", received_result, now=102.0
        )
        self.assertEqual(committed["values"], [19, 20, 43, 46])
        self.assertTrue(committed["completed"])
        self.assertTrue(verify_completed_tile(
            self.queue, self.env.task_id, self.env)["verified"])

    def test_lease_token_never_sent_to_worker(self):
        lease = self.queue.claim("worker-b", queue_name="worker-b", now=101.0)
        task = task_record_from_lease(lease, "worker-b")
        self.assertNotIn("lease_token", str(task))
        self.assertNotIn(lease["lease_token"], str(task))

    def test_wrong_worker_cannot_receive_task(self):
        lease = self.queue.claim("worker-b", queue_name="worker-b", now=101.0)
        with self.assertRaises(DurableSessionError):
            task_record_from_lease(lease, "worker-c")

    def test_stale_lease_cannot_commit_remote_result(self):
        lease = self.queue.claim("worker-b", queue_name="worker-b",
                                 lease_seconds=1, now=101.0)
        task = task_record_from_lease(lease, "worker-b")
        result = compute_task_record(task, "worker-b")
        replacement = self.queue.claim("worker-b", queue_name="worker-b",
                                       lease_seconds=30, now=103.0)
        with self.assertRaises(TaskLeaseError):
            commit_result_record(self.queue, lease, "worker-b", result, now=103.0)
        self.assertIsNotNone(replacement)

    def test_corrupt_result_digest_rejected(self):
        lease = self.queue.claim("worker-b", queue_name="worker-b", now=101.0)
        task = task_record_from_lease(lease, "worker-b")
        result = compute_task_record(task, "worker-b")
        result["result_sha256"] = "0" * 64
        with self.assertRaises(DurableSessionError):
            commit_result_record(self.queue, lease, "worker-b", result, now=102.0)

    def test_existing_worker_session_result_record_commits(self):
        from types import SimpleNamespace

        lease = self.queue.claim("worker-b", queue_name="worker-b", now=101.0)
        task = task_record_from_lease(lease, "worker-b")
        left, right = socket.socketpair()

        class FakeWorkerSession:
            config = SimpleNamespace(worker_id="worker-b")

            def return_result(self, task_id, result):
                send_record(right, {
                    "kind": "result", "worker_id": "worker-b",
                    "task_id": task_id, "result": result,
                })

        try:
            execute_worker_session_message(FakeWorkerSession(), task)
            returned = recv_record(left)
        finally:
            left.close()
            right.close()

        committed = commit_worker_session_result(
            self.queue, lease, "worker-b", returned, now=102.0
        )
        self.assertTrue(committed["completed"])
        self.assertEqual(committed["values"], [19, 20, 43, 46])


if __name__ == "__main__":
    unittest.main()

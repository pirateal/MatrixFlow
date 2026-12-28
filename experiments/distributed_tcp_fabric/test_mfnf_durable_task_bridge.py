"""End-to-end local tests for MFNF tile -> durable queue -> worker -> result."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "experiments" / "network_controller"))

from durable_task_queue import DurableTaskQueue, TaskConflictError, TaskLeaseError
from mfnf_tile_envelope import TileEnvelope
from mfnf_durable_task_bridge import (
    TileTaskError, enqueue_tile, execute_claimed_tile, verify_completed_tile,
)


class DurableTileBridgeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.queue = DurableTaskQueue(Path(self.temp.name) / "tasks.sqlite3")
        self.tile = TileEnvelope(
            session_id="session-01", task_id="tile-matmul-0001",
            source_worker="worker-a", destination_worker="worker-b",
            sequence=7, tensor_id="weights-activations",
            tile_index=(0, 0, 0), dtype="int4", shape=(2, 2, 2),
            payload=bytes((0x12, 0x34, 0x56, 0x77)),
        )

    def tearDown(self):
        self.temp.cleanup()

    def test_tile_executes_on_destination_and_result_is_verified(self):
        first = enqueue_tile(self.queue, self.tile, now=10)
        duplicate = enqueue_tile(self.queue, self.tile, now=11)
        self.assertTrue(first["created"])
        self.assertFalse(duplicate["created"])

        lease = self.queue.claim("worker-b", queue_name="worker-b",
                                 lease_seconds=30, now=12)
        self.assertIsNotNone(lease)
        result = execute_claimed_tile(self.queue, lease, "worker-b", now=13)
        self.assertEqual(result["values"], [19, 20, 43, 46])
        verified = verify_completed_tile(self.queue, self.tile.task_id, self.tile)
        self.assertTrue(verified["verified"])
        self.assertEqual(verified["completed_by"], "worker-b")

    def test_conflicting_task_id_is_rejected(self):
        enqueue_tile(self.queue, self.tile, now=1)
        changed = TileEnvelope(
            session_id=self.tile.session_id, task_id=self.tile.task_id,
            source_worker=self.tile.source_worker,
            destination_worker=self.tile.destination_worker,
            sequence=self.tile.sequence, tensor_id=self.tile.tensor_id,
            tile_index=self.tile.tile_index, dtype=self.tile.dtype,
            shape=self.tile.shape, payload=b"\x00\x00\x00\x00",
        )
        with self.assertRaises(TaskConflictError):
            enqueue_tile(self.queue, changed, now=2)

    def test_worker_crash_reclaim_fences_stale_worker(self):
        enqueue_tile(self.queue, self.tile, max_attempts=2, now=10)
        old = self.queue.claim("worker-b", queue_name="worker-b", lease_seconds=2, now=10)
        self.assertIsNotNone(old)
        new = self.queue.claim("worker-b", queue_name="worker-b", lease_seconds=10, now=13)
        self.assertIsNotNone(new)
        self.assertNotEqual(old["lease_token"], new["lease_token"])
        with self.assertRaises(TaskLeaseError):
            self.queue.complete(self.tile.task_id, "worker-b",
                                old["lease_token"], b"stale", now=14)
        # The restarted worker identity can reclaim its own destination queue.
        self.assertEqual(new["lease_owner"], "worker-b")
        recovered = execute_claimed_tile(self.queue, new, "worker-b", now=14)
        self.assertEqual(recovered["values"], [19, 20, 43, 46])
        self.assertTrue(verify_completed_tile(
            self.queue, self.tile.task_id, self.tile)["verified"])


if __name__ == "__main__":
    unittest.main()

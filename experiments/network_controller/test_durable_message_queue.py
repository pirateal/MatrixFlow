#!/usr/bin/env python3
"""Restart and delivery tests for the durable MFC1 mailbox queue."""
from __future__ import annotations

import hashlib
import tempfile
import unittest
from pathlib import Path

from durable_message_queue import (
    DurableMessageQueue, MessageConflictError, MessageQueueFull,
)


class DurableMessageQueueTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "mailbox.sqlite3"
        self.queue = DurableMessageQueue(
            self.path, max_queue_depth=2, delivery_lease_seconds=5,
            message_ttl_seconds=100,
        )

    def tearDown(self):
        self.tmp.cleanup()

    def test_message_survives_queue_reopen_and_ack_is_idempotent(self):
        frame = b"MFC1-binary-frame\x00\x01payload"
        first = self.queue.enqueue("alice", "bob", "msg-1", frame, now=10)
        self.assertTrue(first["created"])
        reopened = DurableMessageQueue(
            self.path, max_queue_depth=2, delivery_lease_seconds=5,
            message_ttl_seconds=100,
        )
        delivered = reopened.poll("bob", now=11)
        self.assertIsNotNone(delivered)
        self.assertEqual(delivered["frame"], frame)
        self.assertEqual(delivered["frame_sha256"], hashlib.sha256(frame).hexdigest())
        self.assertEqual(delivered["attempts"], 1)
        ack = reopened.acknowledge("bob", "msg-1", now=12)
        self.assertFalse(ack["duplicate"])
        self.assertTrue(reopened.acknowledge("bob", "msg-1", now=13)["duplicate"])
        self.assertIsNone(reopened.poll("bob", now=14))
        self.assertEqual(reopened.stats(now=14)["acked"], 1)

    def test_unacked_delivery_is_redelivered_after_lease_expiry_and_restart(self):
        self.queue.enqueue("alice", "bob", "msg-lease", b"exact-frame", now=1)
        first = self.queue.poll("bob", now=2)
        self.assertEqual(first["attempts"], 1)
        same_lease = self.queue.poll("bob", now=3)
        self.assertEqual(same_lease["frame"], first["frame"])
        self.assertEqual(same_lease["attempts"], 1)

        restarted = DurableMessageQueue(
            self.path, max_queue_depth=2, delivery_lease_seconds=5,
            message_ttl_seconds=100,
        )
        redelivered = restarted.poll("bob", now=8)
        self.assertEqual(redelivered["frame"], b"exact-frame")
        self.assertEqual(redelivered["attempts"], 2)

    def test_duplicate_enqueue_is_idempotent_and_conflict_is_rejected(self):
        self.assertTrue(self.queue.enqueue("alice", "bob", "same-id", b"one", now=1)["created"])
        self.assertFalse(self.queue.enqueue("alice", "bob", "same-id", b"one", now=2)["created"])
        with self.assertRaises(MessageConflictError):
            self.queue.enqueue("alice", "bob", "same-id", b"different", now=3)
        self.assertEqual(self.queue.stats(now=3)["queued"], 1)

    def test_queue_depth_is_bounded_and_ack_releases_capacity(self):
        self.queue.enqueue("alice", "bob", "q1", b"one", now=1)
        self.queue.enqueue("alice", "bob", "q2", b"two", now=1)
        with self.assertRaises(MessageQueueFull):
            self.queue.enqueue("alice", "bob", "q3", b"three", now=1)
        self.queue.poll("bob", now=2)
        self.queue.acknowledge("bob", "q1", now=3)
        self.assertTrue(self.queue.enqueue("alice", "bob", "q3", b"three", now=4)["created"])

    def test_foreign_recipient_cannot_acknowledge(self):
        self.queue.enqueue("alice", "bob", "private-msg", b"data", now=1)
        with self.assertRaises(PermissionError):
            self.queue.acknowledge("carol", "private-msg", now=2)

    def test_expired_message_is_not_delivered(self):
        self.queue.enqueue("alice", "bob", "short-lived", b"data", now=1)
        self.assertIsNone(self.queue.poll("bob", now=102))
        self.assertEqual(self.queue.stats(now=102)["expired"], 1)

    def test_invalid_frames_and_ids_are_rejected(self):
        with self.assertRaises(ValueError):
            self.queue.enqueue("bad sender", "bob", "msg", b"data")
        with self.assertRaises(ValueError):
            self.queue.enqueue("alice", "bob", "msg", b"")
        with self.assertRaises(TypeError):
            self.queue.enqueue("alice", "bob", "msg", "not-bytes")


if __name__ == "__main__":
    unittest.main()

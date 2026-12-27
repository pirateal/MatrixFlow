import socket
import threading
import unittest

from mfnf_worker_session import (
    MAX_RECORD_BYTES, SessionError, recv_record, send_record,
    registration_proof, reconnect_delay,
)

class WorkerSessionPrimitiveTests(unittest.TestCase):
    def test_length_prefixed_record_roundtrip(self):
        left, right = socket.socketpair()
        try:
            send_record(left, {"kind":"task", "task_id":"t-1", "tile":{"dtype":"int4"}})
            self.assertEqual(recv_record(right), {
                "kind":"task", "task_id":"t-1", "tile":{"dtype":"int4"}})
        finally:
            left.close(); right.close()

    def test_registration_proof_is_identity_bound(self):
        proof = registration_proof(b"secret", "worker-a")
        self.assertEqual(proof, registration_proof(b"secret", "worker-a"))
        self.assertNotEqual(proof, registration_proof(b"secret", "worker-b"))
        self.assertNotEqual(proof, registration_proof(b"other", "worker-a"))

    def test_backoff_is_exponential_and_capped(self):
        self.assertEqual([reconnect_delay(i) for i in range(4)], [0.5,1.0,2.0,4.0])
        self.assertEqual(reconnect_delay(100), 30.0)
        with self.assertRaises(ValueError):
            reconnect_delay(-1)

    def test_oversized_record_rejected(self):
        left, right = socket.socketpair()
        try:
            with self.assertRaises(SessionError):
                send_record(left, {"blob":"x" * (MAX_RECORD_BYTES + 1)})
        finally:
            left.close(); right.close()

    def test_zero_length_record_rejected(self):
        left, right = socket.socketpair()
        try:
            left.sendall(b"\\x00\\x00\\x00\\x00")
            with self.assertRaises(SessionError):
                recv_record(right)
        finally:
            left.close(); right.close()

if __name__ == "__main__":
    unittest.main()

#!/usr/bin/env python3
"""Unit tests for authenticated rendezvous and direct-UDP probe frames."""
import base64
import json
import unittest

from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey

from direct_udp_probe import (
    derive_peer_key, make_packet, public_key_b64, seal, unseal, verify_packet,
)


class RendezvousAeadTests(unittest.TestCase):
    def setUp(self):
        self.key = bytes(range(32))
        self.record = {
            "session": "test-run-17-1",
            "worker": "ubuntu-x64",
            "endpoint": {"ip": "198.51.100.12", "port": 42123},
        }

    def test_x25519_peers_derive_the_same_pairwise_key(self):
        left = X25519PrivateKey.generate()
        right = X25519PrivateKey.generate()
        left_key = derive_peer_key(
            left, public_key_b64(right), "run-abc-1"
        )
        right_key = derive_peer_key(
            right, public_key_b64(left), "run-abc-1"
        )
        self.assertEqual(left_key, right_key)
        self.assertEqual(len(left_key), 32)

    def test_x25519_pairwise_key_is_run_scoped(self):
        left = X25519PrivateKey.generate()
        right = X25519PrivateKey.generate()
        peer_public = public_key_b64(right)
        first = derive_peer_key(left, peer_public, "run-abc-1")
        second = derive_peer_key(left, peer_public, "run-abc-2")
        self.assertNotEqual(first, second)

    def test_aes_gcm_round_trip(self):
        encoded = seal(self.record, self.key)
        decoded = unseal(encoded, self.key)
        self.assertEqual(decoded, self.record)

    def test_wrong_key_is_rejected(self):
        encoded = seal(self.record, self.key)
        with self.assertRaises(ValueError):
            unseal(encoded, bytes(reversed(self.key)))

    def test_modified_ciphertext_is_rejected(self):
        encoded = seal(self.record, self.key)
        raw = bytearray(base64.b64decode(encoded))
        raw[-1] ^= 0x80
        with self.assertRaises(ValueError):
            unseal(base64.b64encode(raw).decode("ascii"), self.key)

    def test_unknown_envelope_version_is_rejected(self):
        encoded = seal(self.record, self.key)
        raw = bytearray(base64.b64decode(encoded))
        raw[0] = 99
        with self.assertRaises(ValueError):
            unseal(base64.b64encode(raw).decode("ascii"), self.key)

    def test_key_must_be_256_bits(self):
        with self.assertRaises(ValueError):
            seal(self.record, b"short")


class WorkerJobIdentityTests(unittest.TestCase):
    def test_exact_active_matrix_job_is_accepted(self):
        jobs = [
            {"name": "Direct UDP / ubuntu-x64", "status": "in_progress", "conclusion": None},
            {"name": "Direct UDP / ubuntu-arm64", "status": "queued", "conclusion": None},
        ]
        from direct_udp_probe import is_active_worker_job
        self.assertTrue(is_active_worker_job(jobs, "ubuntu-x64"))
        self.assertFalse(is_active_worker_job(jobs, "ubuntu-arm64"))

    def test_wrong_job_name_or_completed_job_is_rejected(self):
        jobs = [
            {"name": "Direct UDP / ubuntu-arm64", "status": "completed", "conclusion": "success"},
            {"name": "Other job", "status": "in_progress", "conclusion": None},
        ]
        from direct_udp_probe import is_active_worker_job
        self.assertFalse(is_active_worker_job(jobs, "ubuntu-arm64"))
        self.assertFalse(is_active_worker_job(jobs, "ubuntu-x64"))


class ProbeFrameTests(unittest.TestCase):
    def setUp(self):
        self.key = b"k" * 32

    def test_probe_authentication_and_direction(self):
        raw = make_packet(
            self.key, "run-1", "ubuntu-x64", "ubuntu-arm64", 5, "probe"
        )
        valid, record = verify_packet(
            raw, self.key, "run-1", "ubuntu-x64", "ubuntu-arm64"
        )
        self.assertTrue(valid)
        self.assertEqual(record["kind"], "probe")

    def test_ack_authentication_and_sequence(self):
        raw = make_packet(
            self.key, "run-1", "ubuntu-arm64", "ubuntu-x64", 5, "ack",
            ack_sequence=5,
        )
        valid, record = verify_packet(
            raw, self.key, "run-1", "ubuntu-arm64", "ubuntu-x64"
        )
        self.assertTrue(valid)
        self.assertEqual(record["ack_sequence"], 5)

    def test_wrong_peer_or_destination_is_rejected(self):
        raw = make_packet(
            self.key, "run-1", "ubuntu-x64", "ubuntu-arm64", 7, "probe"
        )
        self.assertFalse(verify_packet(
            raw, self.key, "run-1", "ubuntu-arm64", "ubuntu-x64"
        )[0])

    def test_tampered_packet_is_rejected(self):
        raw = json.loads(make_packet(
            self.key, "run-1", "ubuntu-x64", "ubuntu-arm64", 8, "probe"
        ))
        raw["sequence"] = 9
        encoded = json.dumps(raw, sort_keys=True, separators=(",", ":")).encode()
        self.assertFalse(verify_packet(
            encoded, self.key, "run-1", "ubuntu-x64", "ubuntu-arm64"
        )[0])


if __name__ == "__main__":
    unittest.main(verbosity=2)

import base64
import hashlib
import hmac
import json
import unittest

from mfnf_protocol import (
    ACK, DATA, MAX_PAYLOAD, Frame, ProtocolError, decode_frame, encode_frame,
    issue_worker_ticket, verify_worker_ticket,
)

KEY = b"k" * 32


class FrameTests(unittest.TestCase):
    def test_round_trip_and_binary_payload(self):
        payload = bytes(range(256)) * 100
        frame = Frame(DATA, 17, payload, flags=3)
        self.assertEqual(decode_frame(encode_frame(frame, KEY), KEY), frame)

    def test_rejects_tampering_and_wrong_key(self):
        packet = bytearray(encode_frame(Frame(DATA, 1, b"tile"), KEY))
        packet[-33] ^= 1
        with self.assertRaises(ProtocolError):
            decode_frame(bytes(packet), KEY)
        with self.assertRaises(ProtocolError):
            decode_frame(encode_frame(Frame(ACK, 1, b"ok"), KEY), b"x" * 32)

    def test_rejects_truncation_trailing_and_oversize(self):
        packet = encode_frame(Frame(DATA, 1, b"abc"), KEY)
        for bad in (packet[:-1], packet + b"x"):
            with self.assertRaises(ProtocolError):
                decode_frame(bad, KEY)
        with self.assertRaises(ProtocolError):
            encode_frame(Frame(DATA, 1, b"x" * (MAX_PAYLOAD + 1)), KEY)

    def test_rejects_unknown_kind_and_sequence_range(self):
        with self.assertRaises(ProtocolError):
            encode_frame(Frame(99, 0, b""), KEY)
        with self.assertRaises(ProtocolError):
            encode_frame(Frame(DATA, -1, b""), KEY)


class TicketTests(unittest.TestCase):
    def setUp(self):
        self.secret = b"s" * 32

    def test_run_scoped_allowlisted_ticket(self):
        ticket = issue_worker_ticket(self.secret, "run-42", "worker-a",
                                     ttl_seconds=120, now=1000)
        self.assertEqual(verify_worker_ticket(ticket, self.secret, "run-42",
                                              {"worker-a", "worker-b"}, now=1050),
                         "worker-a")

    def test_expiry_run_binding_and_allowlist(self):
        ticket = issue_worker_ticket(self.secret, "run-42", "worker-a",
                                     ttl_seconds=60, now=1000)
        for kwargs in (
            {"expected_run": "run-43", "allowed_workers": {"worker-a"}, "now": 1010},
            {"expected_run": "run-42", "allowed_workers": {"worker-b"}, "now": 1010},
            {"expected_run": "run-42", "allowed_workers": {"worker-a"}, "now": 1060},
        ):
            with self.assertRaises(ProtocolError):
                verify_worker_ticket(ticket, self.secret, **kwargs)

    def test_rejects_long_lifetime_and_tampering(self):
        with self.assertRaises(ProtocolError):
            issue_worker_ticket(self.secret, "run", "worker", 901, now=1)
        ticket = issue_worker_ticket(self.secret, "run", "worker", now=1)
        changed = ("A" if ticket[0] != "A" else "B") + ticket[1:]
        with self.assertRaises(ProtocolError):
            verify_worker_ticket(changed, self.secret, "run", {"worker"}, now=2)

    def test_rejects_malformed_claim_types_without_leaking_type_errors(self):
        malformed_claims = (
            {"v": 1, "run": "run", "worker": [], "iat": 1, "exp": 60},
            {"v": True, "run": "run", "worker": "worker", "iat": 1, "exp": 60},
            {"v": 1, "run": "run", "worker": "worker", "iat": True, "exp": 60},
        )
        for claims in malformed_claims:
            payload = json.dumps(claims, separators=(",", ":")).encode()
            signature = hmac.new(self.secret, payload, hashlib.sha256).digest()
            token = base64.urlsafe_b64encode(payload + signature).decode().rstrip("=")
            with self.assertRaises(ProtocolError):
                verify_worker_ticket(token, self.secret, "run", {"worker"}, now=2)

    def test_rejects_invalid_base64(self):
        with self.assertRaises(ProtocolError):
            verify_worker_ticket("not a valid ticket!", self.secret, "run", {"worker"}, now=2)


if __name__ == "__main__":
    unittest.main()

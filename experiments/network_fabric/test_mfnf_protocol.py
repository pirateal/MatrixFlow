import base64
import hashlib
import hmac
import json
import unittest
import asyncio

from mfnf_protocol import (
    ACK, DATA, HEADER, MAX_PAYLOAD, Frame, ProtocolError, decode_frame, encode_frame,
    issue_worker_ticket, verify_worker_ticket, read_frame, write_frame, SequenceGuard,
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


class SequenceGuardTests(unittest.TestCase):
    def test_accepts_monotonic_sequences(self):
        guard = SequenceGuard()
        for sequence in (0, 1, 7, 0xFFFFFFFF):
            guard.accept(sequence)
        self.assertEqual(guard.highest, 0xFFFFFFFF)

    def test_rejects_duplicate_regression_and_invalid_types(self):
        guard = SequenceGuard()
        guard.accept(4)
        for sequence in (4, 3, -1, 0x100000000, True, 4.0):
            with self.assertRaises(ProtocolError):
                guard.accept(sequence)
        self.assertEqual(guard.highest, 4)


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

    def test_rejects_invalid_issuer_and_verifier_argument_types(self):
        for args in (
            (None, "run", "worker", 30, 1),
            (self.secret, 7, "worker", 30, 1),
            (self.secret, "run", "worker", True, 1),
            (self.secret, "run", "worker", 30, True),
        ):
            with self.assertRaises(ProtocolError):
                issue_worker_ticket(*args)
        ticket = issue_worker_ticket(self.secret, "run", "worker", now=1)
        with self.assertRaises(ProtocolError):
            verify_worker_ticket(ticket, None, "run", {"worker"}, now=2)
        with self.assertRaises(ProtocolError):
            verify_worker_ticket(ticket, self.secret, 7, {"worker"}, now=2)
        with self.assertRaises(ProtocolError):
            verify_worker_ticket(ticket, self.secret, "run", ["worker"], now=2)
        with self.assertRaises(ProtocolError):
            verify_worker_ticket(ticket, self.secret, "run", {"worker"}, now=True)



class StreamFramingTests(unittest.IsolatedAsyncioTestCase):
    async def test_stream_round_trip_and_consecutive_frames(self):
        received = []
        async def handler(reader, writer):
            received.append(await read_frame(reader, KEY))
            received.append(await read_frame(reader, KEY))
            writer.close()
            await writer.wait_closed()
        server = await asyncio.start_server(handler, "127.0.0.1", 0)
        port = server.sockets[0].getsockname()[1]
        async with server:
            reader, writer = await asyncio.open_connection("127.0.0.1", port)
            first, second = Frame(DATA, 1, b"first"), Frame(ACK, 2, b"second")
            await write_frame(writer, first, KEY)
            await write_frame(writer, second, KEY)
            writer.close()
            await writer.wait_closed()
            for _ in range(100):
                if len(received) == 2:
                    break
                await asyncio.sleep(0.01)
        self.assertEqual(received, [first, second])

    async def test_stream_rejects_oversized_header_before_body(self):
        async def handler(reader, writer):
            header = HEADER.pack(b"MFNF", 1, DATA, 0, 1, MAX_PAYLOAD + 1)
            writer.write(header)
            await writer.drain()
            writer.close()
            await writer.wait_closed()
        server = await asyncio.start_server(handler, "127.0.0.1", 0)
        port = server.sockets[0].getsockname()[1]
        async with server:
            reader, writer = await asyncio.open_connection("127.0.0.1", port)
            with self.assertRaises(ProtocolError):
                await read_frame(reader, KEY)
            writer.close()
            await writer.wait_closed()

    async def test_stream_rejects_truncated_frame(self):
        async def handler(reader, writer):
            writer.write(encode_frame(Frame(DATA, 9, b"payload"), KEY)[:-3])
            await writer.drain()
            writer.close()
            await writer.wait_closed()
        server = await asyncio.start_server(handler, "127.0.0.1", 0)
        port = server.sockets[0].getsockname()[1]
        async with server:
            reader, writer = await asyncio.open_connection("127.0.0.1", port)
            with self.assertRaises(ProtocolError):
                await read_frame(reader, KEY)
            writer.close()
            await writer.wait_closed()

if __name__ == "__main__":
    unittest.main()

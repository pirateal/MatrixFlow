import hashlib
import socket
import struct
import unittest

from plain_tcp_fp4_coordinator import (
    HEADER, MAGIC, VERSION, HELLO, TASK, RESULT, DONE,
    generate_packed_fp4, transform_packed_fp4, send_packet, recv_packet,
)

class PlainTcpBaselineTests(unittest.TestCase):
    def test_frame_roundtrip_over_tcp_socketpair(self):
        left, right = socket.socketpair()
        try:
            payload = b"independent plain TCP baseline"
            send_packet(left, TASK, 1, 7, payload)
            kind, peer_id, sequence, received = recv_packet(right)
            self.assertEqual((kind, peer_id, sequence, received), (TASK, 1, 7, payload))
        finally:
            left.close()
            right.close()

    def test_header_is_independent_plain_tcp_magic_and_sha256(self):
        payload = b"payload"
        header = HEADER.pack(MAGIC, VERSION, TASK, 1, 9, len(payload), hashlib.sha256(payload).digest())
        magic, version, kind, peer, sequence, length, digest = HEADER.unpack(header)
        self.assertEqual((magic, version, kind, peer, sequence, length), (b"PTCP", 1, TASK, 1, 9, len(payload)))
        self.assertEqual(digest, hashlib.sha256(payload).digest())
        self.assertNotEqual(magic, b"MF4!")

    def test_packed_fp4_generation_and_transform_match_reference(self):
        count = 1000
        seed = 810123
        worker_id = 2
        sequence = 123
        packed = generate_packed_fp4(count, seed)
        self.assertEqual(len(packed), count // 2)
        values = []
        for index in range(0, count, 2):
            a = (index * 13 + seed * 3 + 7) & 15
            b = ((index + 1) * 13 + seed * 3 + 7) & 15
            values.extend((a, b))
        expected_values = [(v * v + 3 * v + worker_id + sequence) & 15 for v in values]
        expected = bytes(
            (expected_values[i] << 4) | expected_values[i + 1]
            for i in range(0, count, 2)
        )
        self.assertEqual(transform_packed_fp4(packed, worker_id, sequence), expected)

    def test_zero_nodes_and_invalid_odd_generation(self):
        self.assertEqual(generate_packed_fp4(0, 1), b"")
        with self.assertRaises(ValueError):
            generate_packed_fp4(3, 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)

# Re-run the plain TCP FP4 transport baseline against the current runner fleet.

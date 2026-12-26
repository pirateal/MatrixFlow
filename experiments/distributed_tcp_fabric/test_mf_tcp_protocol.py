import hashlib
import socket
import struct
import threading
import unittest

from mf_tcp_protocol import (
    ACK, MAX_PAYLOAD, PEER_DATA, TASK_REQUEST, ProtocolError, Frame,
    _HEADER, encode_frame, recv_exact, recv_frame, send_frame, send_frames,
    pack_fp4, unpack_fp4,
)


class MatrixFlowProtocolTests(unittest.TestCase):
    def test_fp4_all_nibbles_round_trip(self):
        values = list(range(16)) * 17
        self.assertEqual(unpack_fp4(pack_fp4(values), len(values)), values)

    def test_fp4_odd_node_count_padding(self):
        values = [0, 1, 15, 7, 9]
        packed = pack_fp4(values)
        self.assertEqual(len(packed), 3)
        self.assertEqual(unpack_fp4(packed, len(values)), values)

    def test_fp4_rejects_out_of_range_values(self):
        with self.assertRaises(ValueError):
            pack_fp4([0, 16])

    def test_fp4_rejects_nonzero_padding(self):
        with self.assertRaises(ProtocolError):
            unpack_fp4(bytes([0x12]), 1)

    def test_frame_round_trip_over_socketpair(self):
        left, right = socket.socketpair()
        try:
            frame = Frame(PEER_DATA, 7, 1234, bytes(range(256)), flags=3)
            send_frame(left, frame)
            self.assertEqual(recv_frame(right), frame)
        finally:
            left.close()
            right.close()

    def test_batch_frames_round_trip_in_order(self):
        left, right = socket.socketpair()
        frames = [
            Frame(TASK_REQUEST, 2, 101, b"batch-first"),
            Frame(PEER_DATA, 3, 102, bytes(range(64)), flags=4),
            Frame(ACK, 4, 103, b"batch-last"),
        ]
        try:
            send_frames(left, frames)
            self.assertEqual([recv_frame(right) for _ in frames], frames)
        finally:
            left.close()
            right.close()

    def test_task_request_frame_round_trip(self):
        left, right = socket.socketpair()
        frame = Frame(TASK_REQUEST, 4, 17, b"request-work")
        try:
            send_frame(left, frame)
            self.assertEqual(recv_frame(right), frame)
        finally:
            left.close()
            right.close()

    def test_fragmented_tcp_stream(self):
        left, right = socket.socketpair()
        raw = encode_frame(Frame(ACK, 2, 9, b"fragmented"))
        def writer():
            for byte in raw:
                left.sendall(bytes([byte]))
        thread = threading.Thread(target=writer)
        thread.start()
        try:
            self.assertEqual(recv_frame(right), Frame(ACK, 2, 9, b"fragmented"))
        finally:
            thread.join()
            left.close()
            right.close()

    def test_checksum_mismatch_rejected(self):
        raw = bytearray(encode_frame(Frame(PEER_DATA, 1, 1, b"correct")))
        raw[-1] ^= 0x01
        left, right = socket.socketpair()
        try:
            left.sendall(raw)
            with self.assertRaises(ProtocolError):
                recv_frame(right)
        finally:
            left.close()
            right.close()

    def test_truncated_stream_rejected(self):
        left, right = socket.socketpair()
        left.sendall(b"MF4")
        left.close()
        try:
            with self.assertRaises(EOFError):
                recv_frame(right)
        finally:
            right.close()

    def test_oversized_frame_rejected_before_payload_read(self):
        left, right = socket.socketpair()
        digest = hashlib.sha256(b"").digest()
        header = _HEADER.pack(b"MF4!", 1, PEER_DATA, 0, 1, 1, MAX_PAYLOAD + 1, digest)
        left.sendall(header)
        try:
            with self.assertRaises(ProtocolError):
                recv_frame(right)
        finally:
            left.close()
            right.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)

import socket
import unittest

from mf_tcp_protocol import (
    DONE,
    NATIVE_ENABLED,
    ProtocolError,
    TASK,
    Frame,
    generate_fp4_pattern_into,
    recv_frame_into,
    send_frame_buffer,
    transform_fp4_packed_into,
    unpack_fp4,
)


@unittest.skipUnless(NATIVE_ENABLED, "native C transport is required for slab tests")
class DirectionalMemorySlabTests(unittest.TestCase):
    def test_receive_frame_into_caller_owned_slab(self):
        left, right = socket.socketpair()
        payload = bytearray(range(128))
        slab = bytearray(256)
        try:
            send_frame_buffer(left, TASK, 2, 17, payload, flags=5)
            frame = recv_frame_into(right, slab)
            self.assertEqual(frame.frame_type, TASK)
            self.assertEqual(frame.peer_id, 2)
            self.assertEqual(frame.sequence, 17)
            self.assertEqual(frame.flags, 5)
            self.assertIsInstance(frame.payload, memoryview)
            self.assertEqual(bytes(frame.payload), bytes(payload))
        finally:
            left.close()
            right.close()

    def test_native_fp4_pattern_and_transform_match_reference(self):
        count = 1001
        seed = 12345
        worker_id = 3
        sequence = 29
        packed_length = (count + 1) // 2
        source = bytearray(packed_length)
        destination = bytearray(packed_length)

        written = generate_fp4_pattern_into(source, count, seed)
        self.assertEqual(written, packed_length)
        transformed = transform_fp4_packed_into(
            source, destination, count, worker_id, sequence
        )
        self.assertEqual(transformed, packed_length)

        original_values = unpack_fp4(source, count)
        expected = [
            (value * value + 3 * value + worker_id + sequence) & 15
            for value in original_values
        ]
        self.assertEqual(unpack_fp4(destination, count), expected)
        self.assertEqual(destination[-1] & 0x0F, 0)

    def test_native_receive_rejects_small_memory_slab(self):
        left, right = socket.socketpair()
        try:
            send_frame_buffer(left, DONE, 1, 9, bytearray(b"payload-too-large"))
            with self.assertRaises(ProtocolError):
                recv_frame_into(right, bytearray(2))
        finally:
            left.close()
            right.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)

import socket
import threading
import unittest

from mf_tcp_protocol import Frame, recv_frame
from mf_serialized_writer import SerializedFrameWriter


class SerializedFrameWriterTests(unittest.TestCase):
    def test_concurrent_writers_preserve_complete_frame_boundaries(self):
        left, right = socket.socketpair()
        writer = SerializedFrameWriter(left)
        thread_count = 8
        frames_per_thread = 40
        expected = set()
        expected_lock = threading.Lock()

        def produce(worker):
            local = []
            for index in range(frames_per_thread):
                sequence = worker * frames_per_thread + index
                payload = (f"worker={worker};index={index};".encode()
                           + bytes([worker]) * 257)
                local.append(Frame(77, worker, sequence, payload))
            with expected_lock:
                expected.update(local)
            for frame in local:
                writer.send(frame)

        threads = [threading.Thread(target=produce, args=(i,))
                   for i in range(thread_count)]
        for thread in threads:
            thread.start()

        received = []
        try:
            for _ in range(thread_count * frames_per_thread):
                received.append(recv_frame(right))
            for thread in threads:
                thread.join(timeout=10)
                self.assertFalse(thread.is_alive())
            self.assertEqual(set(received), expected)
            self.assertEqual(len(received), len(expected))
            self.assertEqual(writer.frames_sent, len(expected))
            self.assertEqual(writer.bytes_payload_sent,
                             sum(len(frame.payload) for frame in expected))
        finally:
            left.close()
            right.close()

    def test_buffer_send_uses_same_serialization_lock(self):
        left, right = socket.socketpair()
        writer = SerializedFrameWriter(left)
        try:
            writer.send_buffer(78, 3, 9, bytearray(b"buffer-frame"))
            self.assertEqual(recv_frame(right),
                             Frame(78, 3, 9, b"buffer-frame"))
            self.assertEqual(writer.frames_sent, 1)
        finally:
            left.close()
            right.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)

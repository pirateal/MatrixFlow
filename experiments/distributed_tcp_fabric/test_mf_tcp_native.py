import socket
import unittest

from mf_tcp_protocol import Frame, DONE, NATIVE_ENABLED, TASK, recv_frame, send_frame, send_frames


@unittest.skipUnless(NATIVE_ENABLED, "native C transport library has not been compiled")
class MatrixFlowNativeTransportTests(unittest.TestCase):
    def test_zero_length_frame_round_trip(self):
        left, right = socket.socketpair()
        try:
            frame = Frame(DONE, 3, 99, b"", flags=7)
            send_frame(left, frame)
            self.assertEqual(recv_frame(right), frame)
        finally:
            left.close()
            right.close()

    def test_native_batch_frame_send(self):
        left, right = socket.socketpair()
        frames = [Frame(TASK, 2, i, bytes([i]) * 32) for i in range(8)]
        try:
            send_frames(left, frames)
            self.assertEqual([recv_frame(right) for _ in frames], frames)
        finally:
            left.close()
            right.close()

    def test_native_receive_honours_socket_timeout(self):
        left, right = socket.socketpair()
        right.settimeout(0.02)
        try:
            with self.assertRaises(OSError):
                recv_frame(right)
        finally:
            left.close()
            right.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)

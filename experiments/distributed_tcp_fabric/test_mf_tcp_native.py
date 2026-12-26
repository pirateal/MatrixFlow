import socket
import unittest

from mf_tcp_protocol import Frame, DONE, NATIVE_ENABLED, recv_frame, send_frame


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

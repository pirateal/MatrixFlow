import socket
import threading
import unittest

from mf_tcp_protocol import Frame, generate_fp4_pattern_into, recv_frame, send_frame
from mf_vic_remote import VIC_STOP, remote_fp4_transform, serve_connection


class RemoteVirtualCircuitTests(unittest.TestCase):
    def test_remote_fp4_tile_over_persistent_socket(self):
        coordinator, tile = socket.socketpair()
        errors = []

        def run_tile():
            try:
                serve_connection(tile)
            except BaseException as exc:
                errors.append(exc)

        thread = threading.Thread(target=run_tile, daemon=True)
        thread.start()
        try:
            node_count = 257
            packed = bytearray((node_count + 1) // 2)
            generate_fp4_pattern_into(packed, node_count, 123)
            output = remote_fp4_transform(coordinator, packed, node_count, 19)
            self.assertEqual(len(output), len(packed))
            # Independently calculate the expected nibble-wise result.
            expected = bytearray(len(packed))
            for index in range(node_count):
                source = (packed[index // 2] >> (4 if index % 2 == 0 else 0)) & 15
                value = (source * source + 3 * source + 2 + 19) & 15
                if index % 2 == 0:
                    expected[index // 2] |= value << 4
                else:
                    expected[index // 2] |= value
            self.assertEqual(output, expected)
            send_frame(coordinator, Frame(VIC_STOP, 1, 20, b""))
            stopped = recv_frame(coordinator)
            self.assertEqual(stopped.frame_type, VIC_STOP)
            self.assertEqual(stopped.payload, b"MF_VIC_TILE_STOPPED")
        finally:
            coordinator.close()
            tile.close()
            thread.join(timeout=2)
        self.assertFalse(errors, errors)


if __name__ == "__main__":
    unittest.main()

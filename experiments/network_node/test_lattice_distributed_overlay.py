import json
import socket
import threading
import unittest

from lattice_distributed_overlay import (
    BASIS, LatticeShardServer, pair_value, reference_value, _request_on_stream,
)


class LatticePairServiceTests(unittest.TestCase):
    def test_eight_distinct_64_bit_basis_masks(self):
        self.assertEqual(len(BASIS), 8)
        self.assertEqual(len(set(BASIS)), 8)
        self.assertTrue(all(0 <= value < 2**64 for value in BASIS))

    def test_all_256_selectors_are_unique_and_exact(self):
        outputs = [reference_value(selector) for selector in range(256)]
        self.assertEqual(len(set(outputs)), 256)
        self.assertEqual(reference_value(0), 0)

    def test_persistent_pair_service_round_trip(self):
        server = LatticeShardServer(("127.0.0.1", 0), "worker-02")
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with socket.create_connection(server.server_address, timeout=3) as sock:
                for selector in range(256):
                    value, sent, received = _request_on_stream(
                        "worker-02", selector, "task-%03d" % selector, sock
                    )
                    self.assertEqual(value, pair_value(selector, 1))
                    self.assertGreater(sent, 0)
                    self.assertGreater(received, 0)
        finally:
            server.shutdown()
            server.server_close()

    def test_wrong_pair_is_rejected(self):
        server = LatticeShardServer(("127.0.0.1", 0), "worker-02")
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with socket.create_connection(server.server_address, timeout=3) as sock:
                sock.sendall(b'{"op":"lattice_pair","task_id":"bad","selector":1,"pair_index":0}\n')
                response = json.loads(sock.makefile("rb").readline())
            self.assertEqual(response["error"], "PermissionError")
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()

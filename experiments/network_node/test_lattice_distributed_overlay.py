import json
import socket
import threading
import unittest

from lattice_distributed_overlay import (
    BASIS, LatticeShardServer, pair_value, reference_value, run_distributed_lattice, _request_on_stream,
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


    def test_four_worker_orchestrator_uses_three_persistent_streams(self):
        servers = {
            worker: LatticeShardServer(("127.0.0.1", 0), worker)
            for worker in ("worker-02", "worker-03", "worker-04")
        }
        threads = [
            threading.Thread(target=server.serve_forever, daemon=True)
            for server in servers.values()
        ]
        for thread in threads:
            thread.start()
        try:
            openers = {
                worker: (lambda timeout, selected=server:
                         socket.create_connection(selected.server_address, timeout=timeout))
                for worker, server in servers.items()
            }
            report = run_distributed_lattice("worker-01", openers, timeout=5)
            self.assertTrue(report["all_exact"])
            self.assertEqual(report["request_count"], 256)
            self.assertEqual(report["remote_pair_rpc_count"], 768)
            self.assertEqual(report["mux_streams_opened"], 3)
            self.assertEqual(report["unique_outputs"], 256)
            self.assertEqual(
                sum(item["rpc_calls"] for item in report["worker_wire_bytes"].values()),
                768,
            )
        finally:
            for server in servers.values():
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

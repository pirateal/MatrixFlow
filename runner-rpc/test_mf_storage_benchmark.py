#!/usr/bin/env python3
"""Local HTTP integration coverage for span, stripe, mirror and parity layouts."""
import hashlib, pathlib, tempfile, threading, unittest
from mf_storage_node import make_server
from mf_storage_benchmark import store_layout, read_layout, make_input


class DistributedStorageLayoutTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self.tmp.name)
        self.token = "test-token-" + "x" * 48
        self.servers, self.nodes = [], []
        for index in range(4):
            server = make_server(self.root / f"node-{index}", self.token)
            threading.Thread(target=server.serve_forever, daemon=True).start()
            self.servers.append(server)
            self.nodes.append({"url": f"http://127.0.0.1:{server.server_address[1]}", "token": self.token})
        self.source = self.root / "source.bin"
        self.expected = make_input(self.source, 3 * 1024 * 1024 + 177)

    def tearDown(self):
        for server in self.servers:
            server.shutdown()
            server.server_close()
        self.tmp.cleanup()

    def test_round_trip_all_layouts(self):
        for layout in ("span", "stripe", "mirror2", "parity"):
            manifest, physical = store_layout(layout, self.source, self.nodes, 256 * 1024)
            restored = read_layout(manifest, self.nodes)
            self.assertEqual(hashlib.sha256(restored).hexdigest(), self.expected)
            self.assertGreaterEqual(physical, self.source.stat().st_size)

    def test_single_node_failover_contract(self):
        for layout in ("span", "stripe", "mirror2", "parity"):
            manifest, _ = store_layout(layout, self.source, self.nodes, 256 * 1024)
            for failed in range(4):
                outage_nodes = [dict(node) for node in self.nodes]
                outage_nodes[failed]["url"] = "http://127.0.0.1:1"
                if layout in ("span", "stripe"):
                    with self.assertRaises(OSError):
                        read_layout(manifest, outage_nodes)
                else:
                    restored = read_layout(manifest, outage_nodes)
                    self.assertEqual(hashlib.sha256(restored).hexdigest(), self.expected)

    def test_two_node_loss_exceeds_redundancy(self):
        for layout in ("mirror2", "parity"):
            manifest, _ = store_layout(layout, self.source, self.nodes, 256 * 1024)
            outage_nodes = [dict(node) for node in self.nodes]
            outage_nodes[0]["url"] = "http://127.0.0.1:1"
            outage_nodes[2]["url"] = "http://127.0.0.1:1"
            with self.assertRaises(OSError):
                read_layout(manifest, outage_nodes)


if __name__ == "__main__":
    unittest.main()

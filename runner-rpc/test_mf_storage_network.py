#!/usr/bin/env python3
"""Loopback network test for MatrixFlow's distributed RAID shard store."""
import hashlib
import pathlib
import tempfile
import threading
import unittest

from mf_storage_node import make_server
from mf_raid4_network import encode, restore


class NetworkRaidTests(unittest.TestCase):
    def test_network_round_trip_and_one_node_recovery(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            token = "test-token-" + "a" * 48
            servers, threads, urls = [], [], []
            for i in range(4):
                server = make_server(root / f"node-{i}", token)
                thread = threading.Thread(target=server.serve_forever, daemon=True)
                thread.start()
                servers.append(server)
                threads.append(thread)
                urls.append(f"http://127.0.0.1:{server.server_address[1]}")
            try:
                source = root / "test-model.bin"
                source.write_bytes(bytes((i * 19 + 7) % 256 for i in range(1_500_123)))
                manifest = root / "manifest.json"
                encode(source, urls, token, manifest, chunk_size=64 * 1024)
                restored = root / "restored.bin"
                result = restore(urls, token, manifest, restored)
                self.assertEqual(result["status"], "PASS")
                self.assertEqual(restored.read_bytes(), source.read_bytes())
                for missing in range(4):
                    result = restore(urls, token, manifest, restored, {missing})
                    self.assertEqual(result["status"], "PASS")
                    self.assertEqual(restored.read_bytes(), source.read_bytes())
                self.assertEqual(result["sha256"], hashlib.sha256(source.read_bytes()).hexdigest())
            finally:
                for server in servers:
                    server.shutdown()
                    server.server_close()


if __name__ == "__main__":
    unittest.main()

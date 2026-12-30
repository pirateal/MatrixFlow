#!/usr/bin/env python3
"""Loopback integration test for span/mirror/failover benchmark semantics."""
import json
import pathlib
import sys
import tempfile
import threading
import unittest

from mf_storage_node import make_server
from mf_storage_bench import main as benchmark_main


class StorageBenchmarkTests(unittest.TestCase):
    def test_span_mirror_failover_and_rebuild(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            token = "matrixflow-benchmark-test-" + "f" * 48
            servers, threads, urls = [], [], []
            token_files = []
            for i in range(4):
                server = make_server(root / f"node-{i}", token)
                thread = threading.Thread(target=server.serve_forever, daemon=True)
                thread.start()
                servers.append(server)
                threads.append(thread)
                urls.append(f"http://127.0.0.1:{server.server_address[1]}")
                token_file = root / f"token-{i}.txt"
                token_file.write_text(token)
                token_files.append(str(token_file))
            output = root / "result.json"
            old_argv = sys.argv
            sys.argv = [
                "mf_storage_bench.py",
                "--nodes", *urls,
                "--token-files", *token_files,
                "--output", str(output),
                "--work-dir", str(root / "work"),
                "--size-mib", "16",
                "--chunk-mib", "1",
                "--workers", "8",
            ]
            try:
                benchmark_main()
                result = json.loads(output.read_text())
                self.assertEqual(result["status"], "PASS")
                self.assertEqual(result["span"]["read"]["status"], "PASS")
                self.assertEqual(result["mirror2"]["read"]["status"], "PASS")
                self.assertEqual(result["failover"]["read"]["status"], "PASS")
                self.assertGreater(result["failover"]["fallback_reads"], 0)
                self.assertEqual(result["failover"]["rebuild"]["status"], "PASS")
                self.assertGreater(result["failover"]["rebuild"]["restored_copies"], 0)
                self.assertEqual(result["span"]["single_node_loss_read"]["status"], "INCOMPLETE")
                self.assertGreater(result["span"]["single_node_loss_read"]["failed_chunks"], 0)
            finally:
                sys.argv = old_argv
                for server in servers:
                    server.shutdown()
                    server.server_close()


if __name__ == "__main__":
    unittest.main()

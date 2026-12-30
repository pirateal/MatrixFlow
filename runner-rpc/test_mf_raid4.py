#!/usr/bin/env python3
"""Tests for MatrixFlow's four-node 3+1 XOR storage prototype."""
import hashlib
import pathlib
import tempfile
import unittest

from mf_raid4 import encode_file, restore_file


class Raid4Tests(unittest.TestCase):
    def test_round_trip_and_single_node_recovery(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            source = root / "model-fragment.bin"
            source.write_bytes(bytes((i * 37 + 11) % 256 for i in range(2 * 1024 * 1024 + 123)))
            roots = [root / f"node-{i}" for i in range(4)]
            manifest = root / "manifest.json"
            encode_file(source, roots, manifest, chunk_size=256 * 1024)
            restored = root / "restored.bin"
            for missing in (set(), {0}, {1}, {2}, {3}):
                result = restore_file(roots, manifest, restored, missing)
                self.assertEqual(result["status"], "PASS")
                self.assertEqual(restored.read_bytes(), source.read_bytes())
                self.assertEqual(result["sha256"], hashlib.sha256(source.read_bytes()).hexdigest())

    def test_rejects_two_missing_nodes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            source = root / "source.bin"
            source.write_bytes(b"MatrixFlow" * 10000)
            roots = [root / f"n{i}" for i in range(4)]
            manifest = root / "manifest.json"
            encode_file(source, roots, manifest, chunk_size=4096)
            with self.assertRaises(ValueError):
                restore_file(roots, manifest, root / "out.bin", {0, 1})


if __name__ == "__main__":
    unittest.main()

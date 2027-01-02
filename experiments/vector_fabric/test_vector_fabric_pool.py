import csv
import pathlib
import subprocess
import tempfile
import unittest

SOURCE = pathlib.Path(__file__).with_name("vector_fabric_pool.cpp")

class PersistentPoolTest(unittest.TestCase):
    def test_pool_matches_direct_and_reuses_workers(self):
        with tempfile.TemporaryDirectory() as tmp:
            binary = pathlib.Path(tmp) / "pool"
            subprocess.run(["g++", "-O2", "-std=c++17", "-pthread", str(SOURCE), "-o", str(binary)], check=True)
            run = subprocess.run([str(binary), "--quick", "--threads", "2", "--reps", "3"],
                                 check=True, capture_output=True, text=True, timeout=120)
            first, second = run.stdout.split("mode,resolution,", 1)
            rows = list(csv.DictReader(first.splitlines()))
            self.assertEqual(len(rows), 3)
            self.assertEqual(len({row["checksum"] for row in rows}), 1)
            for row in rows:
                for field in ("direct_mt_ms", "threaded_tile_ms", "pool_render_ms", "bin_ms", "pool_total_ms"):
                    self.assertGreater(float(row[field]), 0.0)
                self.assertGreaterEqual(float(row["pool_startup_ms"]), 0.0)
                self.assertGreater(int(row["nonempty_tiles"]), 0)
                self.assertGreater(int(row["primitive_tile_refs"]), 0)
            reuse_rows = list(csv.DictReader(("mode,resolution," + second).splitlines()))
            self.assertEqual(len(reuse_rows), 3)
            for row in reuse_rows:
                self.assertGreater(float(row["bin_rebuild_ms"]), 0.0)
                self.assertGreater(float(row["row_pool_ms"]), 0.0)
                self.assertGreater(float(row["morton_pool_ms"]), 0.0)
                self.assertGreater(int(row["primitive_tile_refs"]), 0)

if __name__ == "__main__":
    unittest.main()

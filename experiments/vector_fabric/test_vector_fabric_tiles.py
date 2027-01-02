import csv, pathlib, subprocess, tempfile, unittest
SOURCE = pathlib.Path(__file__).with_name("vector_fabric_tiles.cpp")
class TileFabricTest(unittest.TestCase):
    def test_cpu_tile_paths_match_direct(self):
        with tempfile.TemporaryDirectory() as tmp:
            binary = pathlib.Path(tmp) / "tiles"
            subprocess.run(["g++", "-O2", "-std=c++17", "-pthread", str(SOURCE), "-o", str(binary)], check=True)
            result = subprocess.run([str(binary), "--quick", "--threads", "2", "--reps", "3"], check=True, capture_output=True, text=True, timeout=90)
            rows = list(csv.DictReader(result.stdout.splitlines()))
            self.assertEqual(len(rows), 4)
            checksums = {row["checksum"] for row in rows}
            self.assertEqual(len(checksums), 1)
            for row in rows:
                self.assertGreater(float(row["direct_mt_ms"]), 0)
                self.assertGreater(float(row["bin_ms"]), 0)
                self.assertGreater(float(row["tile_render_ms"]), 0)
                self.assertGreater(int(row["primitive_tile_refs"]), 0)
                self.assertGreaterEqual(int(row["nonempty_tiles"]), 1)
if __name__ == "__main__":
    unittest.main()

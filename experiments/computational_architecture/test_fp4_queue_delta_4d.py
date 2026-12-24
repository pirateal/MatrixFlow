import json
import pathlib
import subprocess
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parent

class QueueDelta4DTests(unittest.TestCase):
    def test_queue_matches_scan_and_full(self):
        with tempfile.TemporaryDirectory() as td:
            exe = pathlib.Path(td) / "pass24"
            src = ROOT / "fp4_queue_delta_4d.cpp"
            subprocess.run(["c++", "-O2", "-std=c++17", str(src), "-o", str(exe)], check=True, cwd=ROOT)
            run = subprocess.run([str(exe), "--tiles", "4", "--iterations", "4",
                                  "--changed-tiles", "3", "--repeats", "1"],
                                 check=True, capture_output=True, text=True)
            result = json.loads(run.stdout)
            self.assertTrue(result["exact_match"])
            self.assertGreater(result["queue_tile_iterations"], 0)
            self.assertLessEqual(result["queue_tile_iterations"], result["full_tile_iterations"])

if __name__ == "__main__":
    unittest.main()

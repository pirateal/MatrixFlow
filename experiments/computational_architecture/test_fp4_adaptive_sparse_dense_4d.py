import json
import pathlib
import subprocess
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parent

class AdaptiveSparseDenseTests(unittest.TestCase):
    def test_adaptive_switch_matches_full_and_sparse_references(self):
        with tempfile.TemporaryDirectory() as td:
            exe = pathlib.Path(td) / "pass28"
            subprocess.run(["c++", "-O2", "-std=c++17",
                            str(ROOT / "fp4_adaptive_sparse_dense_4d.cpp"),
                            "-o", str(exe)], check=True, cwd=ROOT)
            for changed in (1, 3, 8):
                for threshold in (25, 50, 75):
                    run = subprocess.run([str(exe), "--tiles", "4", "--iterations", "4",
                                          "--changed-tiles", str(changed),
                                          "--threshold-percent", str(threshold),
                                          "--repeats", "2"],
                                         check=True, capture_output=True, text=True)
                    result = json.loads(run.stdout)
                    self.assertTrue(result["exact_match"])
                    self.assertGreater(result["pass27_sparse_ms"], 0)
                    self.assertGreater(result["pass28_adaptive_ms"], 0)
                    self.assertGreaterEqual(result["peak_deviation_tiles"], 0)

if __name__ == "__main__":
    unittest.main()

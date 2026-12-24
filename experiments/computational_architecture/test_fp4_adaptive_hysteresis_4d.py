import json
import pathlib
import subprocess
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parent

class AdaptiveHysteresisTests(unittest.TestCase):
    def test_hysteresis_matches_sparse_and_full_references(self):
        with tempfile.TemporaryDirectory() as td:
            exe = pathlib.Path(td) / "pass29"
            subprocess.run(["c++", "-O2", "-std=c++17",
                            str(ROOT / "fp4_adaptive_hysteresis_4d.cpp"),
                            "-o", str(exe)], check=True, cwd=ROOT)
            for changed in (1, 3, 8):
                for min_remaining in (1, 2, 3):
                    run = subprocess.run([str(exe), "--tiles", "4", "--iterations", "4",
                                          "--changed-tiles", str(changed),
                                          "--threshold-percent", "50",
                                          "--min-remaining", str(min_remaining),
                                          "--repeats", "2"],
                                         check=True, capture_output=True, text=True)
                    result = json.loads(run.stdout)
                    self.assertTrue(result["exact_match"])
                    self.assertEqual(result["min_remaining"], min_remaining)
                    self.assertGreater(result["pass27_sparse_ms"], 0)
                    self.assertGreater(result["pass29_adaptive_ms"], 0)

if __name__ == "__main__":
    unittest.main()

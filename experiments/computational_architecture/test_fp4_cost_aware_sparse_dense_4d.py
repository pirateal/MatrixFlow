import json
import pathlib
import subprocess
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parent

class CostAwareControllerTests(unittest.TestCase):
    def test_cost_controller_matches_sparse_and_full_references(self):
        with tempfile.TemporaryDirectory() as td:
            exe = pathlib.Path(td) / "pass30"
            subprocess.run(["c++", "-O2", "-std=c++17",
                            str(ROOT / "fp4_cost_aware_sparse_dense_4d.cpp"),
                            "-o", str(exe)], check=True, cwd=ROOT)
            for changed in (1, 3, 8, 16):
                run = subprocess.run([str(exe), "--tiles", "4", "--iterations", "4",
                                      "--changed-tiles", str(changed),
                                      "--margin-percent", "5", "--repeats", "2"],
                                     check=True, capture_output=True, text=True)
                result = json.loads(run.stdout)
                self.assertTrue(result["exact_match"])
                self.assertEqual(result["margin_percent"], 5)
                self.assertGreater(result["pass27_sparse_ms"], 0)
                self.assertGreater(result["pass30_cost_aware_ms"], 0)
                self.assertGreaterEqual(result["predicted_sparse_future_ms"], 0)
                self.assertGreaterEqual(result["predicted_dense_future_ms"], 0)

if __name__ == "__main__":
    unittest.main()

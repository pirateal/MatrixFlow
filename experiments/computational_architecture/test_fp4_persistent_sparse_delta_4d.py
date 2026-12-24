import json
import pathlib
import subprocess
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parent

class PersistentSparseDeltaTests(unittest.TestCase):
    def test_sparse_deviations_reconstruct_exactly(self):
        with tempfile.TemporaryDirectory() as td:
            exe = pathlib.Path(td) / "pass25"
            subprocess.run(["c++", "-O2", "-std=c++17", str(ROOT / "fp4_persistent_sparse_delta_4d.cpp"),
                            "-o", str(exe)], check=True, cwd=ROOT)
            for changed in (1, 3, 8):
                run = subprocess.run([str(exe), "--tiles", "4", "--iterations", "4",
                                      "--changed-tiles", str(changed), "--repeats", "1"],
                                     check=True, capture_output=True, text=True)
                result = json.loads(run.stdout)
                self.assertTrue(result["exact_match"])
                self.assertGreaterEqual(result["peak_deviation_tiles"], 0)
                self.assertGreater(result["background_trajectory_bytes"], 0)
                self.assertGreaterEqual(result["delta_payload_bytes"], 0)

if __name__ == "__main__":
    unittest.main()

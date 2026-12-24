import json
import pathlib
import subprocess
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parent

class GenerationStampedSparseTests(unittest.TestCase):
    def test_generation_stamped_engine_matches_both_references(self):
        with tempfile.TemporaryDirectory() as td:
            exe = pathlib.Path(td) / "pass27"
            subprocess.run(["c++", "-O2", "-std=c++17",
                            str(ROOT / "fp4_generation_stamped_sparse_4d.cpp"),
                            "-o", str(exe)], check=True, cwd=ROOT)
            for changed in (1, 3, 8):
                run = subprocess.run([str(exe), "--tiles", "4", "--iterations", "4",
                                      "--changed-tiles", str(changed), "--repeats", "2"],
                                     check=True, capture_output=True, text=True)
                result = json.loads(run.stdout)
                self.assertTrue(result["exact_match"])
                self.assertGreaterEqual(result["peak_deviation_tiles"], 0)
                self.assertGreater(result["pass25_hash_containers_ms"], 0)
                self.assertGreater(result["pass27_generation_stamped_ms"], 0)

if __name__ == "__main__":
    unittest.main()

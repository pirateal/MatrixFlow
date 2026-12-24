import pathlib
import subprocess
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parent

class EventDriven4DTests(unittest.TestCase):
    def test_sparse_update_matches_full_recomputation(self):
        with tempfile.TemporaryDirectory() as td:
            exe = pathlib.Path(td) / "pass23"
            src = ROOT / "fp4_event_driven_4d.cpp"
            subprocess.run(["c++", "-O2", "-std=c++17", str(src), "-o", str(exe)], check=True, cwd=ROOT)
            run = subprocess.run([str(exe), "--smoke"], check=True, capture_output=True, text=True)
            self.assertIn('"exact_match":true', run.stdout)
            self.assertNotIn('"checksum":0', run.stdout)

    def test_sparse_change_has_less_work_than_full_update(self):
        with tempfile.TemporaryDirectory() as td:
            exe = pathlib.Path(td) / "pass23"
            src = ROOT / "fp4_event_driven_4d.cpp"
            subprocess.run(["c++", "-O2", "-std=c++17", str(src), "-o", str(exe)], check=True, cwd=ROOT)
            run = subprocess.run([str(exe), "--tiles", "4", "--iterations", "4", "--changed-tiles", "1"],
                                 check=True, capture_output=True, text=True)
            import json
            result = json.loads(run.stdout)
            self.assertTrue(result["exact_match"])
            self.assertLess(result["recomputed_tile_iterations"], result["full_tile_iterations"])

if __name__ == "__main__":
    unittest.main()

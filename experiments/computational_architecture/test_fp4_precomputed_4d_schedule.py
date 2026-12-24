import pathlib
import subprocess
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parent

class Scheduled4DTests(unittest.TestCase):
    def test_precomputed_schedule_exact_and_runs(self):
        with tempfile.TemporaryDirectory() as td:
            exe = pathlib.Path(td) / "pass20"
            src = ROOT / "fp4_precomputed_4d_schedule.cpp"
            subprocess.run(["c++", "-O2", "-std=c++17", str(src), "-o", str(exe)], check=True, cwd=ROOT)
            run = subprocess.run([str(exe), "--smoke"], check=True, capture_output=True, text=True)
            self.assertIn('"exact_match":true', run.stdout)
            self.assertIn('"experiment":"pass20_precomputed_4d_schedule"', run.stdout)

if __name__ == "__main__":
    unittest.main()

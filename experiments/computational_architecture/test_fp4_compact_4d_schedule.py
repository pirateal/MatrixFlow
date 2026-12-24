import pathlib
import subprocess
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parent

class CompactScheduleTests(unittest.TestCase):
    def test_compact_schedule_exact(self):
        with tempfile.TemporaryDirectory() as td:
            exe = pathlib.Path(td) / "pass21"
            src = ROOT / "fp4_compact_4d_schedule.cpp"
            subprocess.run(["c++", "-O2", "-std=c++17", str(src), "-o", str(exe)], check=True, cwd=ROOT)
            run = subprocess.run([str(exe), "--smoke"], check=True, capture_output=True, text=True)
            self.assertIn('"exact_match":true', run.stdout)
            self.assertIn('"schedule_bytes":384', run.stdout)
            self.assertIn('"state_bytes":512', run.stdout)
            self.assertNotIn('"checksum":0', run.stdout)

    def test_index_capacity_is_checked(self):
        with tempfile.TemporaryDirectory() as td:
            exe = pathlib.Path(td) / "pass21"
            src = ROOT / "fp4_compact_4d_schedule.cpp"
            subprocess.run(["c++", "-O2", "-std=c++17", str(src), "-o", str(exe)], check=True, cwd=ROOT)
            run = subprocess.run([str(exe), "--tiles", "17"], capture_output=True, text=True)
            self.assertNotEqual(run.returncode, 0)
            self.assertIn("capacity", run.stderr)

if __name__ == "__main__":
    unittest.main()

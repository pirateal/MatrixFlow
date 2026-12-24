import pathlib
import subprocess
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parent

class TopologyOperatorSeparationTests(unittest.TestCase):
    def test_separated_topology_is_exact_and_same_size(self):
        with tempfile.TemporaryDirectory() as td:
            exe = pathlib.Path(td) / "pass22"
            src = ROOT / "fp4_topology_operator_separation.cpp"
            subprocess.run(["c++", "-O2", "-std=c++17", str(src), "-o", str(exe)], check=True, cwd=ROOT)
            run = subprocess.run([str(exe), "--smoke"], check=True, capture_output=True, text=True)
            self.assertIn('"exact_match":true', run.stdout)
            self.assertIn('"soa_schedule_bytes":384', run.stdout)
            self.assertIn('"aos_schedule_bytes":384', run.stdout)
            self.assertNotIn('"checksum":0', run.stdout)

    def test_16_bit_capacity_is_checked(self):
        with tempfile.TemporaryDirectory() as td:
            exe = pathlib.Path(td) / "pass22"
            src = ROOT / "fp4_topology_operator_separation.cpp"
            subprocess.run(["c++", "-O2", "-std=c++17", str(src), "-o", str(exe)], check=True, cwd=ROOT)
            run = subprocess.run([str(exe), "--tiles", "17"], capture_output=True, text=True)
            self.assertNotEqual(run.returncode, 0)
            self.assertIn("capacity", run.stderr)

if __name__ == "__main__":
    unittest.main()

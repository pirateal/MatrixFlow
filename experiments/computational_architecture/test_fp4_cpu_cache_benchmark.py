import pathlib
import re
import subprocess
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parent


class CpuCacheBenchmarkTests(unittest.TestCase):
    def test_compiles_runs_and_reports_all_working_sets(self):
        with tempfile.TemporaryDirectory() as td:
            exe = pathlib.Path(td) / "fp4_cpu_cache_benchmark"
            subprocess.run(
                ["c++", "-O2", "-std=c++17",
                 str(ROOT / "fp4_cpu_cache_benchmark.cpp"), "-o", str(exe)],
                check=True, cwd=ROOT,
            )
            result = subprocess.run(
                [str(exe), "--rounds", "2", "--repeats", "3"],
                check=True, capture_output=True, text=True, timeout=90,
            )
            lines = result.stdout.splitlines()
            info = next((x for x in lines if x.startswith("MATRIXFLOW_PASS34_CPU_INFO ")), None)
            self.assertIsNotNone(info)
            self.assertRegex(info, r"cache_source=(CPUID|Linux sysfs|Windows API)")
            self.assertRegex(info, r"l3_kb=[1-9][0-9]*")
            rows = [x for x in lines if re.match(r"^\d+,\d+,\d+,", x)]
            self.assertEqual(len(rows), 9)
            for row in rows:
                fields = row.split(",")
                self.assertEqual(len(fields), 6)
                self.assertGreater(int(fields[0]), 0)
                self.assertGreater(int(fields[1]), 0)
                self.assertGreater(float(fields[3]), 0.0)
                self.assertGreater(float(fields[4]), 0.0)


if __name__ == "__main__":
    unittest.main()

import pathlib
import re
import subprocess
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parent


class SameOperationCacheComparisonTests(unittest.TestCase):
    def test_same_boolean_workload_matches_across_all_layouts(self):
        with tempfile.TemporaryDirectory() as td:
            exe = pathlib.Path(td) / "fp4_same_operation_cache_compare"
            subprocess.run(
                [
                    "c++", "-O2", "-std=c++17", "-mavx2",
                    "-fno-tree-vectorize", "-fno-tree-slp-vectorize",
                    str(ROOT / "fp4_same_operation_cache_compare.cpp"),
                    "-o", str(exe),
                ],
                check=True,
                cwd=ROOT,
            )
            result = subprocess.run(
                [str(exe), "--smoke", "--rounds", "2", "--repeats", "3"],
                check=True,
                capture_output=True,
                text=True,
                timeout=90,
            )
            lines = result.stdout.splitlines()
            info = next(
                (line for line in lines if line.startswith("MATRIXFLOW_PASS35_CPU_INFO ")),
                None,
            )
            self.assertIsNotNone(info)
            self.assertIn("avx2_kernel_compiled=true", info)
            self.assertIn("avx2_supported=true", info)
            rows = [line for line in lines if re.match(r"^\d+,\d+,\d+,", line)]
            self.assertEqual(len(rows), 9)
            for row in rows:
                fields = row.split(",")
                self.assertEqual(len(fields), 13)
                byte_bytes, bit_bytes, nodes = map(int, fields[:3])
                self.assertEqual(byte_bytes, nodes)
                self.assertLessEqual(bit_bytes, byte_bytes // 2 + 32)
                self.assertEqual(fields[4], "3")
                self.assertTrue(all(float(fields[i]) > 0 for i in (5, 6, 7, 8, 9, 10, 11)))
                self.assertGreater(int(fields[12]), 0)


if __name__ == "__main__":
    unittest.main()

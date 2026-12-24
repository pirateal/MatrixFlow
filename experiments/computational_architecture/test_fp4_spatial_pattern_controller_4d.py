import json
import pathlib
import subprocess
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parent


class SpatialPatternControllerTests(unittest.TestCase):
    def test_clustered_even_and_random_patterns_match_exact_reference(self):
        with tempfile.TemporaryDirectory() as td:
            exe = pathlib.Path(td) / "pass31"
            subprocess.run(
                ["c++", "-O2", "-std=c++17",
                 str(ROOT / "fp4_spatial_pattern_controller_4d.cpp"),
                 "-o", str(exe)],
                check=True, cwd=ROOT,
            )
            for pattern in ("clustered", "even", "random"):
                for changed in (1, 3, 8, 16):
                    run = subprocess.run(
                        [str(exe), "--tiles", "4", "--iterations", "4",
                         "--changed-tiles", str(changed), "--pattern", pattern,
                         "--margin-percent", "5", "--repeats", "2"],
                        check=True, capture_output=True, text=True,
                    )
                    result = json.loads(run.stdout)
                    self.assertEqual(result["pattern"], pattern)
                    self.assertEqual(result["changed_input_tiles"], changed)
                    self.assertTrue(result["exact_match"])
                    self.assertGreater(result["pass27_sparse_ms"], 0)
                    self.assertGreater(result["pass31_adaptive_ms"], 0)

    def test_invalid_pattern_is_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            exe = pathlib.Path(td) / "pass31"
            subprocess.run(
                ["c++", "-O2", "-std=c++17",
                 str(ROOT / "fp4_spatial_pattern_controller_4d.cpp"),
                 "-o", str(exe)],
                check=True, cwd=ROOT,
            )
            run = subprocess.run(
                [str(exe), "--tiles", "4", "--iterations", "2",
                 "--changed-tiles", "1", "--pattern", "unknown"],
                capture_output=True, text=True,
            )
            self.assertNotEqual(run.returncode, 0)


if __name__ == "__main__":
    unittest.main()

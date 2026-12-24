import json
import pathlib
import subprocess
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parent


class RobustCostControllerTests(unittest.TestCase):
    def test_robust_controller_matches_sparse_and_full_references(self):
        with tempfile.TemporaryDirectory() as td:
            exe = pathlib.Path(td) / "pass33"
            subprocess.run(
                ["c++", "-O2", "-std=c++17",
                 str(ROOT / "fp4_robust_cost_controller_4d.cpp"),
                 "-o", str(exe)],
                check=True, cwd=ROOT,
            )
            for pattern in ("clustered", "even", "random"):
                for changed in (1, 3, 8, 16):
                    run = subprocess.run(
                        [str(exe), "--tiles", "4", "--iterations", "4",
                         "--changed-tiles", str(changed), "--pattern", pattern,
                         "--margin-percent", "5", "--repeats", "2",
                         "--calibration-repeats", "3", "--history-window", "3"],
                        check=True, capture_output=True, text=True,
                    )
                    result = json.loads(run.stdout)
                    self.assertEqual(result["pattern"], pattern)
                    self.assertEqual(result["changed_input_tiles"], changed)
                    self.assertEqual(result["calibration_repeats"], 3)
                    self.assertTrue(result["exact_match"])
                    self.assertGreater(result["pass27_sparse_ms"], 0)
                    self.assertGreater(result["pass33_robust_ms"], 0)

    def test_invalid_history_window_is_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            exe = pathlib.Path(td) / "pass33"
            subprocess.run(
                ["c++", "-O2", "-std=c++17",
                 str(ROOT / "fp4_robust_cost_controller_4d.cpp"),
                 "-o", str(exe)],
                check=True, cwd=ROOT,
            )
            run = subprocess.run(
                [str(exe), "--tiles", "4", "--iterations", "2",
                 "--changed-tiles", "1", "--history-window", "0"],
                capture_output=True, text=True,
            )
            self.assertEqual(run.returncode, 2)


if __name__ == "__main__":
    unittest.main()

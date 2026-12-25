import json
import pathlib
import subprocess
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parent


class QueueScanSpatialTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.exe = pathlib.Path(cls.temp.name) / "queue_scan_spatial"
        subprocess.run(
            ["c++", "-O2", "-std=c++17", "-Wall", "-Wextra",
             str(ROOT / "fp4_queue_scan_spatial_4d.cpp"), "-o", str(cls.exe)],
            check=True, cwd=ROOT,
        )

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_all_spatial_patterns_match_full_reference(self):
        for pattern in ("clustered", "even", "random"):
            for changed in (1, 5, 12):
                with self.subTest(pattern=pattern, changed=changed):
                    run = subprocess.run(
                        [str(self.exe), "--tiles", "4", "--iterations", "3",
                         "--changed-tiles", str(changed), "--pattern", pattern,
                         "--repeats", "1"],
                        check=True, capture_output=True, text=True,
                    )
                    result = json.loads(run.stdout)
                    self.assertEqual(result["pattern"], pattern)
                    self.assertEqual(result["changed_input_tiles"], changed)
                    self.assertTrue(result["exact_match"])
                    self.assertGreater(result["background_build_ms"], 0)
                    self.assertGreater(result["scan_delta_ms"], 0)
                    self.assertGreater(result["queue_delta_including_index_setup_ms"], 0)
                    self.assertGreaterEqual(result["queue_end_to_end_estimate_ms"],
                                            result["background_build_ms"])
                    self.assertGreaterEqual(result["initial_frontier_tiles"], changed)
                    self.assertGreaterEqual(result["initial_frontier_fraction"], 0.0)
                    self.assertLessEqual(result["initial_frontier_fraction"], 1.0)
                    self.assertGreater(result["frontier_measure_ms"], 0.0)

    def test_invalid_pattern_is_rejected(self):
        run = subprocess.run(
            [str(self.exe), "--tiles", "4", "--iterations", "2",
             "--changed-tiles", "1", "--pattern", "unknown"],
            capture_output=True, text=True,
        )
        self.assertNotEqual(run.returncode, 0)


if __name__ == "__main__":
    unittest.main()

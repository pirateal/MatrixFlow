import json
import pathlib
import subprocess
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parent
SOURCE = ROOT / "fp4_queue_scan_spatial_controller_4d.cpp"


class SpatialFrontierControllerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.exe = pathlib.Path(cls.temp.name) / "pass39"
        subprocess.run(
            ["c++", "-O2", "-std=c++17", "-Wall", "-Wextra",
             str(SOURCE), "-o", str(cls.exe)],
            check=True, cwd=ROOT,
        )

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_frontier_policy_matches_all_three_references(self):
        for pattern in ("clustered", "even", "random"):
            for changed in (2, 8, 16):
                with self.subTest(pattern=pattern, changed=changed):
                    run = subprocess.run(
                        [str(self.exe), "--tiles", "4", "--iterations", "2",
                         "--changed-tiles", str(changed), "--pattern", pattern,
                         "--small-max", "8", "--frontier-ratio-max", "4.5",
                         "--repeats", "1"],
                        check=True, capture_output=True, text=True,
                    )
                    result = json.loads(run.stdout)
                    self.assertTrue(result["exact_match"])
                    self.assertEqual(result["pattern"], pattern)
                    self.assertEqual(result["changed_input_tiles"], changed)
                    self.assertGreaterEqual(result["initial_frontier_tiles"], changed)
                    self.assertGreaterEqual(result["frontier_per_source"], 1.0)
                    self.assertIn(result["selected"], ("queue", "scan"))
                    self.assertGreater(result["adaptive_total_ms"], 0)
                    self.assertGreaterEqual(result["policy_decision_ms"], 0)

    def test_small_dirty_policy_is_configurable_and_queue_selected(self):
        run = subprocess.run(
            [str(self.exe), "--tiles", "4", "--iterations", "2",
             "--changed-tiles", "2", "--pattern", "random",
             "--small-max", "8", "--repeats", "1"],
            check=True, capture_output=True, text=True,
        )
        self.assertEqual(json.loads(run.stdout)["selected"], "queue")

    def test_frontier_ratio_distinguishes_clustered_from_dispersed_high_density(self):
        expected = {"clustered": "queue", "random": "scan"}
        for pattern, selected in expected.items():
            with self.subTest(pattern=pattern):
                run = subprocess.run(
                    [str(self.exe), "--tiles", "12", "--iterations", "2",
                     "--changed-tiles", "64", "--pattern", pattern,
                     "--small-max", "32", "--frontier-ratio-max", "4.5",
                     "--repeats", "1"],
                    check=True, capture_output=True, text=True,
                )
                result = json.loads(run.stdout)
                self.assertTrue(result["exact_match"])
                self.assertEqual(result["selected"], selected)
                self.assertGreater(result["frontier_per_source"], 4.5 if selected == "scan" else 1.0)

    def test_unknown_pattern_is_rejected(self):
        run = subprocess.run(
            [str(self.exe), "--tiles", "4", "--iterations", "2",
             "--changed-tiles", "1", "--pattern", "unknown"],
            capture_output=True, text=True,
        )
        self.assertNotEqual(run.returncode, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)

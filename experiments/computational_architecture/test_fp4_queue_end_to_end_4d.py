import json
import pathlib
import subprocess
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parent
SOURCE = ROOT / "fp4_queue_end_to_end_4d.cpp"


class QueueEndToEndAccountingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.exe = pathlib.Path(cls.temp.name) / "pass38"
        subprocess.run(
            ["c++", "-O2", "-std=c++17", "-Wall", "-Wextra", "-pedantic",
             str(SOURCE), "-o", str(cls.exe)],
            check=True, cwd=ROOT,
        )

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_full_scan_queue_paths_match_and_report_setup_costs(self):
        for queries in (1, 2):
            result = json.loads(subprocess.check_output(
                [str(self.exe), "--tiles", "4", "--iterations", "2",
                 "--changed-tiles", "8", "--queries", str(queries), "--repeats", "2"],
                text=True,
            ))
            self.assertTrue(result["exact_match"])
            self.assertTrue(result["background_included"])
            self.assertTrue(result["queue_setup_included"])
            self.assertEqual(result["queries_reusing_background"], queries)
            self.assertGreater(result["full_recompute_ms"], 0)
            self.assertGreater(result["scan_end_to_end_ms"], 0)
            self.assertGreater(result["queue_end_to_end_ms"], 0)
            self.assertGreaterEqual(result["queue_dependency_setup_ms"], 0)

    def test_invalid_query_count_is_rejected(self):
        run = subprocess.run(
            [str(self.exe), "--tiles", "4", "--iterations", "2",
             "--changed-tiles", "8", "--queries", "33"],
            capture_output=True, text=True,
        )
        self.assertNotEqual(run.returncode, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)

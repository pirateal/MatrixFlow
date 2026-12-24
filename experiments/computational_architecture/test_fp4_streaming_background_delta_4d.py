import json
import pathlib
import subprocess
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parent

class StreamingBackgroundTests(unittest.TestCase):
    def test_streamed_background_matches_full_recomputation(self):
        with tempfile.TemporaryDirectory() as td:
            exe = pathlib.Path(td) / "pass26"
            subprocess.run(["c++", "-O2", "-std=c++17", str(ROOT / "fp4_streaming_background_delta_4d.cpp"),
                            "-o", str(exe)], check=True, cwd=ROOT)
            for changed in (1, 3, 8):
                run = subprocess.run([str(exe), "--tiles", "4", "--iterations", "4",
                                      "--changed-tiles", str(changed), "--repeats", "1"],
                                     check=True, capture_output=True, text=True)
                result = json.loads(run.stdout)
                self.assertTrue(result["exact_match"])
                self.assertTrue(result["background_streamed"])
                self.assertEqual(result["stored_trajectory_frames"], 2)
                self.assertEqual(result["two_frame_background_bytes"], 2 * result["background_frame_bytes"])
                self.assertEqual(result["full_trajectory_bytes"], 5 * result["background_frame_bytes"])
                self.assertEqual(result["avoided_full_trajectory_bytes"], 3 * result["background_frame_bytes"])

if __name__ == "__main__":
    unittest.main()

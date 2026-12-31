import csv
import json
import tempfile
import unittest
from pathlib import Path

from dxgi_benchmark import percentile, summarize_samples, write_report


class DxgiBenchmarkTests(unittest.TestCase):
    def test_percentile_empty_and_single(self):
        self.assertIsNone(percentile([], 0.95))
        self.assertEqual(percentile([4.0], 0.95), 4.0)

    def test_summarizes_fresh_fps_and_capture_latency(self):
        result = summarize_samples(
            duration_seconds=2.0,
            frame_times=[1.0, 1.02, 1.04, 1.06],
            capture_durations_ms=[2.0, 3.0, 5.0, 4.0],
            empty_polls=6,
            health_samples=[
                {"state": "OK"},
                {"state": "BLACK_FRAME"},
                {"state": "UNCHANGED_FRAMES"},
                {"state": "OK"},
            ],
            frame_size=(1280, 720),
        )
        self.assertEqual(result["fresh_frames"], 4)
        self.assertEqual(result["fresh_fps"], 2.0)
        self.assertEqual(result["no_new_frame_polls"], 6)
        self.assertEqual(result["black_frames"], 1)
        self.assertEqual(result["unchanged_warnings"], 1)
        self.assertEqual(result["last_frame_size"], [1280, 720])
        self.assertEqual(result["capture_call_ms_p50"], 4.0)
        self.assertEqual(result["frame_interval_ms_p50"], 20.0)

    def test_single_frame_does_not_divide_by_zero(self):
        result = summarize_samples(
            duration_seconds=1.0,
            frame_times=[10.0],
            capture_durations_ms=[1.0],
            empty_polls=5,
            health_samples=[],
            frame_size=(640, 480),
        )
        self.assertEqual(result["fresh_fps"], 1.0)
        self.assertEqual(result["frame_interval_ms_p50"], 0.0)

    def test_writes_json_and_csv(self):
        with tempfile.TemporaryDirectory() as folder:
            results = [{
                "status": "ok", "capture_state_label": "minimized", "device_index": 1, "output_index": 0,
                "fresh_fps": 59.8, "output_label": "RX 570 / monitor",
            }]
            json_path, csv_path = write_report(results, Path(folder), {"python": "3.11"})
            payload = json.loads(json_path.read_text(encoding="utf-8"))
            self.assertEqual(payload["schema"], "matrixflow.dxgi.benchmark.v1")
            self.assertEqual(payload["results"][0]["fresh_fps"], 59.8)
            with csv_path.open(encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(rows[0]["device_index"], "1")
            self.assertEqual(rows[0]["capture_state_label"], "minimized")


if __name__ == "__main__":
    unittest.main()

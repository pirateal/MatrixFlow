import csv
import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from benchmark_dayz_detector import (
    list_validation_images,
    percentile,
    summarize_inference,
    write_report,
)


class DetectorBenchmarkTests(unittest.TestCase):
    def test_percentile(self):
        self.assertIsNone(percentile([], 0.95))
        self.assertEqual(percentile([3.0], 0.95), 3.0)
        self.assertEqual(percentile([1.0, 2.0, 3.0, 4.0], 0.95), 4.0)

    def test_summary_includes_throughput_and_classes(self):
        result = summarize_inference(
            [10.0, 20.0, 30.0],
            {"infected": 4, "survivor_npc": 2},
            warmup_images=2,
            images_available=8,
            device="cpu",
            image_size=640,
        )
        self.assertEqual(result["iterations"], 3)
        self.assertEqual(result["latency_ms_mean"], 20.0)
        self.assertEqual(result["throughput_images_per_second"], 50.0)
        self.assertEqual(result["detections_by_class"]["infected"], 4)

    def test_validation_image_listing_is_limited_and_sorted(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "images" / "val"
            root.mkdir(parents=True)
            for name in ("c.png", "a.jpg", "b.jpeg", "skip.txt"):
                path = root / name
                if path.suffix in {".png", ".jpg", ".jpeg"}:
                    Image.new("RGB", (16, 16)).save(path)
                else:
                    path.write_text("not an image", encoding="utf-8")
            selected = list_validation_images(Path(folder), 2)
            self.assertEqual([path.name for path in selected], ["a.jpg", "b.jpeg"])

    def test_report_round_trip(self):
        with tempfile.TemporaryDirectory() as folder:
            report = {
                "schema": "matrixflow.dayz.detector-benchmark.v1",
                "weights": "best.pt",
                "dataset": "validation",
                "summary": {
                    "iterations": 2,
                    "throughput_images_per_second": 40.0,
                    "detections_by_class": {"infected": 3},
                },
            }
            json_path, csv_path = write_report(report, Path(folder))
            self.assertEqual(json.loads(json_path.read_text())["summary"]["iterations"], 2)
            with csv_path.open(encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(rows[0]["iterations"], "2")
            self.assertIn("infected", rows[0]["detections_by_class"])


if __name__ == "__main__":
    unittest.main()

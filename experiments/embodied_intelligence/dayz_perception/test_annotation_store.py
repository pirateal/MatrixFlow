import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from io import BytesIO
from PIL import Image

from annotation_store import (
    CLASS_NAMES, load_annotations, save_annotations, validate_box, export_yolo_dataset,
)


def make_archive(root: Path, count: int = 8) -> Path:
    (root / "frames").mkdir(parents=True, exist_ok=True)
    with (root / "manifest.jsonl").open("w", encoding="utf-8") as manifest:
        for sequence in range(1, count + 1):
            output = BytesIO()
            Image.new("RGB", (64, 48), (sequence * 10 % 255, 30, 90)).save(output, format="JPEG")
            payload = output.getvalue()
            filename = f"frame_{sequence:08d}_{hashlib.sha256(payload).hexdigest()[:12]}.jpg"
            (root / "frames" / filename).write_bytes(payload)
            record = {
                "schema": "matrixflow.observation.frame.v1",
                "sequence": sequence,
                "captured_at": "2027-01-01T00:00:00+11:00",
                "source": {"kind": "display", "name": "Display 2"},
                "image": {
                    "file": f"frames/{filename}", "encoding": "jpeg",
                    "width": 64, "height": 48, "bytes": len(payload),
                    "sha256": hashlib.sha256(payload).hexdigest(),
                },
                "health": {"state": "OK"},
            }
            manifest.write(json.dumps(record) + "\n")
    return root


class AnnotationStoreTests(unittest.TestCase):
    def test_validate_box_and_class_name(self):
        result = validate_box({"class_id": 1, "bbox": [0.1, 0.2, 0.6, 0.8]})
        self.assertEqual(result["class_name"], CLASS_NAMES[1])
        self.assertEqual(len(result["bbox"]), 4)

    def test_reject_out_of_range_or_zero_area_box(self):
        with self.assertRaises(ValueError):
            validate_box({"class_id": 0, "bbox": [-0.1, 0.1, 0.5, 0.5]})
        with self.assertRaises(ValueError):
            validate_box({"class_id": 0, "bbox": [0.5, 0.5, 0.5, 0.5]})

    def test_save_and_load_annotations(self):
        with tempfile.TemporaryDirectory() as folder:
            archive = Path(folder)
            make_archive(archive, 2)
            annotations = {
                1: {
                    "sequence": 1, "image_file": "frames/frame_00000001.jpg",
                    "boxes": [{"class_id": 0, "bbox": [0.1, 0.1, 0.4, 0.8]}],
                },
                2: {
                    "sequence": 2, "image_file": "frames/frame_00000002.jpg",
                    "boxes": [],
                },
            }
            save_annotations(archive, annotations)
            loaded = load_annotations(archive)
            self.assertEqual(len(loaded), 2)
            self.assertEqual(loaded[1]["boxes"][0]["class_name"], "player")
            self.assertEqual(loaded[2]["boxes"], [])

    def test_yolo_export_creates_group_separated_train_and_val(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            archive = make_archive(root / "archive", 8)
            annotations = {}
            for sequence in range(1, 9):
                annotations[sequence] = {
                    "sequence": sequence,
                    "image_file": f"frames/frame_{sequence:08d}.jpg",
                    "boxes": ([{"class_id": 1, "bbox": [0.1, 0.2, 0.5, 0.9]}] if sequence % 2 else []),
                }
            save_annotations(archive, annotations)
            output = root / "dataset"
            report = export_yolo_dataset(archive, output, validation_ratio=0.25, group_size=2)
            self.assertEqual(report["images"]["train"] + report["images"]["val"], 8)
            self.assertTrue((output / "data.yaml").is_file())
            self.assertTrue((output / "labels" / "train").is_dir())
            self.assertTrue((output / "labels" / "val").is_dir())
            self.assertTrue(report["train_groups"])
            self.assertTrue(report["validation_groups"])
            self.assertFalse(set(report["train_groups"]) & set(report["validation_groups"]))
            self.assertGreater(report["boxes_by_class"]["infected"], 0)

    def test_temporal_group_requirement(self):
        with tempfile.TemporaryDirectory() as folder:
            archive = make_archive(Path(folder) / "archive", 4)
            save_annotations(archive, {
                sequence: {
                    "sequence": sequence, "image_file": f"frames/frame_{sequence:08d}.jpg",
                    "boxes": [],
                } for sequence in range(1, 5)
            })
            with self.assertRaises(ValueError):
                export_yolo_dataset(archive, Path(folder) / "dataset", group_size=20)

    def test_tampered_frame_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            archive = make_archive(root / "archive", 4)
            annotations = {
                sequence: {
                    "sequence": sequence, "image_file": f"frames/frame_{sequence:08d}.jpg",
                    "boxes": [],
                } for sequence in range(1, 5)
            }
            save_annotations(archive, annotations)
            first = next((archive / "frames").glob("*.jpg"))
            first.write_bytes(b"tampered")
            with self.assertRaises(ValueError):
                export_yolo_dataset(archive, root / "dataset", group_size=2)


if __name__ == "__main__":
    unittest.main()

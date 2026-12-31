import tempfile
import unittest
from pathlib import Path

from vision_model import vision_model_spec


class VisionModelSpecTests(unittest.TestCase):
    def test_defaults_to_generic_cpu_baseline(self):
        self.assertEqual(vision_model_spec({}), ("yolov8n.pt", "yolov8n", False))

    def test_uses_local_custom_checkpoint(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "dayz_npc_best.pt"
            path.write_bytes(b"model placeholder")
            resolved, label, custom = vision_model_spec({
                "MF_FABRIC_VISION_WEIGHTS": str(path),
                "MF_FABRIC_VISION_MODEL_NAME": "dayz-npc-v1",
            })
            self.assertEqual(resolved, str(path.resolve()))
            self.assertEqual(label, "dayz-npc-v1")
            self.assertTrue(custom)

    def test_rejects_missing_custom_checkpoint_instead_of_silently_falling_back(self):
        with self.assertRaises(FileNotFoundError):
            vision_model_spec({"MF_FABRIC_VISION_WEIGHTS": "/missing/dayz_best.pt"})

    def test_model_label_is_bounded(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "best.pt"
            path.write_bytes(b"x")
            _, label, _ = vision_model_spec({
                "MF_FABRIC_VISION_WEIGHTS": str(path),
                "MF_FABRIC_VISION_MODEL_NAME": "x" * 200,
            })
            self.assertEqual(len(label), 80)


if __name__ == "__main__":
    unittest.main()

import hashlib
import tempfile
import unittest
from io import BytesIO
from pathlib import Path

from PIL import Image

from frame_recorder import FrameRecorder, load_manifest, read_verified_frame


def jpeg_bytes(color=(40, 80, 120)):
    buffer = BytesIO()
    Image.new("RGB", (64, 48), color).save(buffer, format="JPEG")
    return buffer.getvalue()


class FrameRecorderTests(unittest.TestCase):
    def test_record_round_trip_and_checksum(self):
        with tempfile.TemporaryDirectory() as folder:
            recorder = FrameRecorder(folder)
            payload = jpeg_bytes()
            record = recorder.record(1, payload, "display", "Display 2")
            self.assertEqual(record["image"]["sha256"], hashlib.sha256(payload).hexdigest())
            loaded = load_manifest(folder)
            self.assertEqual(len(loaded), 1)
            self.assertEqual(read_verified_frame(folder, loaded[0]), payload)

    def test_corrupt_image_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(ValueError):
                FrameRecorder(folder).record(1, b"not an image", "display", "Display 2")

    def test_storage_limit_is_enforced(self):
        with tempfile.TemporaryDirectory() as folder:
            payload = jpeg_bytes()
            recorder = FrameRecorder(folder, max_bytes=len(payload) - 1)
            with self.assertRaises(OSError):
                recorder.record(1, payload, "display", "Display 2")
            self.assertEqual(list((Path(folder) / "frames").glob("*.jpg")), [])

    def test_path_traversal_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(ValueError):
                read_verified_frame(folder, {"image": {"file": "../secret.jpg", "sha256": "bad"}})

    def test_checksum_mismatch_is_detected(self):
        with tempfile.TemporaryDirectory() as folder:
            recorder = FrameRecorder(folder)
            record = recorder.record(1, jpeg_bytes(), "display", "Display 2")
            (Path(folder) / record["image"]["file"]).write_bytes(b"tampered")
            with self.assertRaises(ValueError):
                read_verified_frame(folder, record)


if __name__ == "__main__":
    unittest.main()

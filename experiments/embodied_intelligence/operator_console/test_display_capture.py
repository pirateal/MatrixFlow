import unittest

from PIL import Image

from display_capture import FrameHealth, display_region


class FakeCapture:
    monitors = [
        {"left": 0, "top": 0, "width": 3840, "height": 1080},
        {"left": 0, "top": 0, "width": 1920, "height": 1080},
        {"left": 1920, "top": 0, "width": 1920, "height": 1080},
    ]


class DisplayCaptureTests(unittest.TestCase):
    def test_second_display_region(self):
        self.assertEqual(
            display_region(FakeCapture(), 2),
            {"left": 1920, "top": 0, "width": 1920, "height": 1080},
        )

    def test_invalid_display_is_rejected(self):
        with self.assertRaises(ValueError):
            display_region(FakeCapture(), 3)

    def test_black_frame_detected(self):
        health = FrameHealth()
        result = health.inspect(Image.new("RGB", (320, 180), (0, 0, 0)))
        self.assertEqual(result["state"], "BLACK_FRAME")

    def test_changing_frames_are_ok(self):
        health = FrameHealth()
        health.inspect(Image.new("RGB", (320, 180), (20, 20, 20)))
        result = health.inspect(Image.new("RGB", (320, 180), (180, 180, 180)))
        self.assertEqual(result["state"], "OK")

    def test_static_scene_is_reported_as_unchanged_not_failure(self):
        health = FrameHealth()
        image = Image.new("RGB", (320, 180), (80, 100, 120))
        results = [health.inspect(image) for _ in range(7)]
        self.assertEqual(results[-1]["state"], "UNCHANGED_FRAMES")


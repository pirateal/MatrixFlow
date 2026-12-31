import unittest

from observation_source import SOURCE_SCHEMA, build_source_metadata


class ObservationSourceTests(unittest.TestCase):
    def test_window_source_metadata(self):
        result = build_source_metadata(
            capture_mode="window",
            source_name="DayZ",
            source_size=(1920, 1080),
            encoded_size=(1280, 720),
            captured_at="2027-01-01T00:00:00Z",
        )
        self.assertEqual(result["schema"], SOURCE_SCHEMA)
        self.assertEqual(result["source_kind"], "window")
        self.assertEqual(result["capture_backend"], "mss-window")
        self.assertEqual(result["source_width"], 1920)
        self.assertEqual(result["encoded_width"], 1280)

    def test_display_and_dxgi_adapter_identity(self):
        display = build_source_metadata(
            capture_mode="display", source_name="Display 2",
            source_size=(1920, 1080), encoded_size=(1280, 720), display_index=2,
        )
        dxgi = build_source_metadata(
            capture_mode="dxgi", source_name="GPU 1 / Output 0",
            source_size=(2560, 1440), encoded_size=(1280, 720),
            gpu_device_index=1, gpu_output_index=0,
        )
        self.assertEqual(display["display_index"], 2)
        self.assertEqual(dxgi["gpu_device_index"], 1)
        self.assertEqual(dxgi["gpu_output_index"], 0)
        self.assertEqual(dxgi["capture_backend"], "dxcam-dxgi")

    def test_obs_metadata(self):
        result = build_source_metadata(
            capture_mode="obs", source_name="DayZ Game Capture",
            source_size=(1920, 1080), encoded_size=(1280, 720),
        )
        self.assertEqual(result["source_kind"], "game_capture")
        self.assertEqual(result["capture_backend"], "obs-websocket")

    def test_rejects_missing_required_gpu_or_display_ids(self):
        with self.assertRaises(ValueError):
            build_source_metadata(
                capture_mode="display", source_name="Display",
                source_size=(10, 10), encoded_size=(10, 10),
            )
        with self.assertRaises(ValueError):
            build_source_metadata(
                capture_mode="dxgi", source_name="Output",
                source_size=(10, 10), encoded_size=(10, 10), gpu_device_index=0,
            )

    def test_rejects_unknown_modes_and_invalid_dimensions(self):
        with self.assertRaises(ValueError):
            build_source_metadata(
                capture_mode="unknown", source_name="X",
                source_size=(10, 10), encoded_size=(10, 10),
            )
        with self.assertRaises(ValueError):
            build_source_metadata(
                capture_mode="window", source_name="X",
                source_size=(0, 10), encoded_size=(10, 10),
            )


if __name__ == "__main__":
    unittest.main()

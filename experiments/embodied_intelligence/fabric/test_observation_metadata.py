import unittest

from observation_metadata import sanitize_source_metadata


class ObservationMetadataTests(unittest.TestCase):
    def test_whitelisted_ros_camera_metadata_survives(self):
        result = sanitize_source_metadata({
            "ros_topic": "/robot/front/image",
            "camera_frame_id": "front_optical",
            "captured_at": "2027-01-01T00:00:00Z",
            "stamp_sec": 123,
            "stamp_nanosec": 456,
            "ignored_private_field": "do not forward",
            "camera_info": {
                "width": 640, "height": 480,
                "distortion_model": "plumb_bob",
                "d": [0.1, 0.2], "k": [1.0] * 9, "r": [1.0] * 9,
                "p": [1.0] * 12, "binning_x": 1, "binning_y": 1,
                "frame_id": "front_optical",
            },
        })
        self.assertEqual(result["ros_topic"], "/robot/front/image")
        self.assertEqual(result["camera_frame_id"], "front_optical")
        self.assertEqual(result["camera_info"]["width"], 640)
        self.assertEqual(len(result["camera_info"]["k"]), 9)
        self.assertNotIn("ignored_private_field", result)

    def test_non_dictionary_is_empty(self):
        self.assertEqual(sanitize_source_metadata(None), {})
        self.assertEqual(sanitize_source_metadata("secret"), {})

    def test_invalid_camera_arrays_are_dropped(self):
        result = sanitize_source_metadata({
            "camera_info": {"k": [1.0] * 20, "p": [float("nan")] * 12}
        })
        self.assertNotIn("k", result.get("camera_info", {}))
        self.assertNotIn("p", result.get("camera_info", {}))

    def test_oversized_metadata_is_bounded(self):
        result = sanitize_source_metadata({
            "ros_topic": "/" + "x" * 10000,
            "camera_frame_id": "y" * 10000,
            "camera_info": {"k": [1.0] * 9},
        }, max_bytes=512)
        self.assertLessEqual(len(str(result).encode("utf-8")), 1024)
        self.assertLessEqual(len(result.get("ros_topic", "")), 256)


if __name__ == "__main__":
    unittest.main()

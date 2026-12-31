import base64
import unittest
from types import SimpleNamespace

from matrixflow_daisy_ros2.protocol import (
    build_agent_frame, camera_info_to_dict, scale_camera_info, validate_endpoint,
)


class ROS2ProtocolTests(unittest.TestCase):
    def test_remote_endpoint_requires_tls(self):
        self.assertEqual(validate_endpoint("wss://example.invalid/session/path"), "wss://example.invalid/session/path")
        with self.assertRaises(ValueError):
            validate_endpoint("ws://example.invalid/session")
        with self.assertRaises(ValueError):
            validate_endpoint("ws://127.0.0.1:8765/session?token=secret")
        with self.assertRaises(ValueError):
            validate_endpoint("wss://user:pass@example.invalid/session")

    def test_loopback_ws_allowed(self):
        self.assertEqual(validate_endpoint("ws://127.0.0.1:8765/local"), "ws://127.0.0.1:8765/local")

    def test_agent_frame_matches_existing_v1_envelope(self):
        jpeg = b"fake-jpeg-payload"
        frame = build_agent_frame(
            session_id="session-1", frame_id=7, source_topic="/front/image",
            width=640, height=480, jpeg_bytes=jpeg, camera_frame_id="camera_optical",
            stamp_sec=10, stamp_nanosec=20,
            source_width=1920, source_height=1080,
        )
        self.assertEqual(frame["type"], "frame")
        self.assertEqual(frame["protocol"], 1)
        self.assertEqual(frame["frame_id"], 7)
        self.assertEqual(frame["source_size"], [640, 480])
        self.assertEqual(base64.b64decode(frame["image"]), jpeg)
        self.assertEqual(frame["source_metadata"]["ros_topic"], "/front/image")
        self.assertEqual(frame["source_metadata"]["camera_frame_id"], "camera_optical")
        self.assertEqual(frame["source_metadata"]["schema"], "matrixflow.observation.source.v1")
        self.assertEqual(frame["source_metadata"]["source_kind"], "ros2_camera")
        self.assertEqual(frame["source_metadata"]["source_width"], 1920)
        self.assertEqual(frame["source_metadata"]["encoded_width"], 640)

    def test_camera_info_serializes_calibration(self):
        header = SimpleNamespace(frame_id="cam")
        msg = SimpleNamespace(
            width=640, height=480, distortion_model="plumb_bob",
            d=[0.1, 0.2], k=list(range(9)), r=list(range(9)), p=list(range(12)),
            binning_x=1, binning_y=2, header=header,
        )
        result = camera_info_to_dict(msg)
        self.assertEqual(result["frame_id"], "cam")
        self.assertEqual(result["width"], 640)
        self.assertEqual(len(result["k"]), 9)

    def test_camera_info_intrinsics_follow_resized_image(self):
        source = {
            "width": 1920,
            "height": 1080,
            "k": [1000.0, 0.0, 960.0, 0.0, 900.0, 540.0, 0.0, 0.0, 1.0],
            "p": [1000.0, 0.0, 960.0, 12.0, 0.0, 900.0, 540.0, 24.0, 0.0, 0.0, 1.0, 0.0],
            "d": [0.1, 0.2],
            "r": [1.0] * 9,
        }
        resized = scale_camera_info(source, 960, 540)
        self.assertEqual(resized["width"], 960)
        self.assertEqual(resized["height"], 540)
        self.assertAlmostEqual(resized["k"][0], 500.0)
        self.assertAlmostEqual(resized["k"][2], 480.0)
        self.assertAlmostEqual(resized["k"][4], 450.0)
        self.assertAlmostEqual(resized["k"][5], 270.0)
        self.assertAlmostEqual(resized["p"][3], 6.0)
        self.assertAlmostEqual(resized["p"][7], 12.0)
        self.assertEqual(resized["d"], source["d"])
        self.assertEqual(resized["r"], source["r"])
        self.assertEqual(source["k"][0], 1000.0, "input calibration must not be mutated")

    def test_camera_info_rejects_missing_source_dimensions(self):
        self.assertIsNone(scale_camera_info({"k": [1.0] * 9}, 640, 480))
        self.assertIsNone(scale_camera_info(None, 640, 480))

    def test_invalid_frame_dimensions_are_rejected(self):
        with self.assertRaises(ValueError):
            build_agent_frame(
                session_id="s", frame_id=1, source_topic="/camera",
                width=0, height=480, jpeg_bytes=b"jpeg",
            )


if __name__ == "__main__":
    unittest.main()

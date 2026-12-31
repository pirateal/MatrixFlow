import base64
import unittest
from types import SimpleNamespace

from matrixflow_daisy_ros2.protocol import (
    build_agent_frame, camera_info_to_dict, validate_endpoint,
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
        )
        self.assertEqual(frame["type"], "frame")
        self.assertEqual(frame["protocol"], 1)
        self.assertEqual(frame["frame_id"], 7)
        self.assertEqual(frame["source_size"], [640, 480])
        self.assertEqual(base64.b64decode(frame["image"]), jpeg)
        self.assertEqual(frame["source_metadata"]["ros_topic"], "/front/image")
        self.assertEqual(frame["source_metadata"]["camera_frame_id"], "camera_optical")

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

    def test_invalid_frame_dimensions_are_rejected(self):
        with self.assertRaises(ValueError):
            build_agent_frame(
                session_id="s", frame_id=1, source_topic="/camera",
                width=0, height=480, jpeg_bytes=b"jpeg",
            )


if __name__ == "__main__":
    unittest.main()

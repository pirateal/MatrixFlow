from __future__ import annotations

import os
import time
import uuid
from io import BytesIO

from PIL import Image

import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image as ImageMessage
from std_msgs.msg import String
from vision_msgs.msg import Detection2DArray

from .protocol import build_agent_frame, camera_info_to_dict, scale_camera_info
from .relay_client import MatrixFlowRelayClient
from .detection_mapper import scene_to_detection_array


class DaisyImageBridge(Node):
    def __init__(self):
        super().__init__("matrixflow_daisy_image_bridge")
        self.declare_parameter("image_topic", "/camera/image")
        self.declare_parameter("camera_info_topic", "")
        self.declare_parameter("goal", "Observe the camera scene and report notable changes. Do not control the robot.")
        self.declare_parameter("max_width", 1280)
        self.declare_parameter("jpeg_quality", 75)
        self.declare_parameter("max_fps", 2.0)

        endpoint = str(os.environ.get("MATRIXFLOW_WS_ENDPOINT", "")).strip()
        self.image_topic = str(self.get_parameter("image_topic").value)
        self.goal = str(self.get_parameter("goal").value)[:500]
        self.max_width = max(320, min(1920, int(self.get_parameter("max_width").value)))
        self.jpeg_quality = max(40, min(92, int(self.get_parameter("jpeg_quality").value)))
        self.max_fps = max(0.1, min(15.0, float(self.get_parameter("max_fps").value)))
        self.bridge = CvBridge()
        self.session_id = str(uuid.uuid4())
        self.frame_id = 0
        self.last_frame_time = 0.0
        self.camera_info = None
        self.events = self.create_publisher(String, "~/events", 20)
        self.detections = self.create_publisher(Detection2DArray, "~/detections", 10)

        if not endpoint:
            self.relay = None
            self.get_logger().error(
                "No endpoint configured. Set MATRIXFLOW_WS_ENDPOINT or the endpoint parameter; value will not be logged."
            )
        else:
            try:
                self.relay = MatrixFlowRelayClient(endpoint, self.session_id)
                self.relay.start()
                self.get_logger().info("MatrixFlow relay client started; endpoint credential is hidden.")
            except ValueError as exc:
                self.relay = None
                self.get_logger().error(f"Invalid MatrixFlow endpoint: {exc}")

        self.image_subscription = self.create_subscription(
            ImageMessage, self.image_topic, self.on_image, qos_profile_sensor_data
        )
        camera_topic = str(self.get_parameter("camera_info_topic").value).strip()
        self.camera_subscription = None
        if camera_topic:
            self.camera_subscription = self.create_subscription(
                CameraInfo, camera_topic, self.on_camera_info, qos_profile_sensor_data
            )
        self.event_timer = self.create_timer(0.1, self.publish_relay_events)
        self.get_logger().info(f"Listening for camera images on {self.image_topic}")

    def on_camera_info(self, message: CameraInfo) -> None:
        try:
            self.camera_info = camera_info_to_dict(message)
        except Exception as exc:
            self.get_logger().warning(f"CameraInfo conversion failed: {type(exc).__name__}")

    def on_image(self, message: ImageMessage) -> None:
        if self.relay is None:
            return
        now = time.monotonic()
        if now - self.last_frame_time < (1.0 / self.max_fps):
            return
        try:
            cv_image = self.bridge.imgmsg_to_cv2(message, desired_encoding="rgb8")
            image = Image.fromarray(cv_image, mode="RGB")
            original_width, original_height = image.size
            if original_width > self.max_width:
                target_height = max(1, round(original_height * self.max_width / original_width))
                image = image.resize((self.max_width, target_height), Image.Resampling.LANCZOS)
            output = BytesIO()
            image.save(output, format="JPEG", quality=self.jpeg_quality, optimize=True)
            self.frame_id += 1
            stamp = message.header.stamp
            frame = build_agent_frame(
                session_id=self.session_id,
                frame_id=self.frame_id,
                source_topic=self.image_topic,
                width=image.width,
                height=image.height,
                jpeg_bytes=output.getvalue(),
                goal=self.goal,
                camera_frame_id=message.header.frame_id,
                source_width=original_width,
                source_height=original_height,
                stamp_sec=int(stamp.sec),
                stamp_nanosec=int(stamp.nanosec),
                camera_info=scale_camera_info(self.camera_info, image.width, image.height),
            )
            self.relay.submit_frame(frame)
            self.last_frame_time = now
        except Exception as exc:
            self.get_logger().warning(f"Image conversion/encoding failed: {type(exc).__name__}: {exc}")

    def publish_relay_events(self) -> None:
        if self.relay is None:
            return
        for event in self.relay.pop_events():
            message = String()
            message.data = __import__("json").dumps(event, ensure_ascii=False, separators=(",", ":"))
            self.events.publish(message)
            if event.get("type") == "scene_result":
                payload = event.get("payload")
                if isinstance(payload, dict):
                    try:
                        self.detections.publish(scene_to_detection_array(payload))
                    except (TypeError, ValueError) as exc:
                        self.get_logger().warning(
                            f"Detection2DArray mapping skipped: {type(exc).__name__}"
                        )
            if event.get("type") == "bridge_status":
                self.get_logger().info(
                    f"MatrixFlow bridge: {event.get('state')} (attempt {event.get('attempt', 0)})"
                )

    def destroy_node(self):
        if self.relay is not None:
            self.relay.stop()
        return super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = DaisyImageBridge()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

from __future__ import annotations

import math
from typing import Any

from vision_msgs.msg import Detection2D, Detection2DArray, ObjectHypothesisWithPose


def scene_to_detection_array(payload: dict[str, Any]) -> Detection2DArray:
    """Map MatrixFlow screen-space tracks to the standard ROS 2 Detection2DArray."""
    if not isinstance(payload, dict):
        raise ValueError("scene payload must be an object")
    result = Detection2DArray()
    metadata = payload.get("source_metadata")
    metadata = metadata if isinstance(metadata, dict) else {}
    result.header.frame_id = str(metadata.get("camera_frame_id") or "matrixflow_camera")[:256]
    stamp_sec = metadata.get("stamp_sec")
    stamp_nanosec = metadata.get("stamp_nanosec")
    if isinstance(stamp_sec, int) and not isinstance(stamp_sec, bool) and 0 <= stamp_sec <= 10**12:
        result.header.stamp.sec = stamp_sec
    if isinstance(stamp_nanosec, int) and not isinstance(stamp_nanosec, bool) and 0 <= stamp_nanosec < 1_000_000_000:
        result.header.stamp.nanosec = stamp_nanosec

    screen_size = payload.get("screen_size")
    if not isinstance(screen_size, (list, tuple)) or len(screen_size) != 2:
        raise ValueError("scene payload must include screen_size [width,height]")
    image_width, image_height = int(screen_size[0]), int(screen_size[1])
    if image_width <= 0 or image_height <= 0:
        raise ValueError("screen_size dimensions must be positive")

    objects = payload.get("objects")
    if not isinstance(objects, list):
        objects = []
    for item in objects[:500]:
        if not isinstance(item, dict):
            continue
        bbox = item.get("bbox")
        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            continue
        try:
            x1, y1, x2, y2 = (float(value) for value in bbox)
            confidence = float(item.get("confidence", 0.0))
        except (TypeError, ValueError, OverflowError):
            continue
        values = (x1, y1, x2, y2, confidence)
        if not all(math.isfinite(value) for value in values):
            continue
        x1 = max(0.0, min(float(image_width), x1))
        x2 = max(0.0, min(float(image_width), x2))
        y1 = max(0.0, min(float(image_height), y1))
        y2 = max(0.0, min(float(image_height), y2))
        if x2 <= x1 or y2 <= y1:
            continue

        detection = Detection2D()
        detection.header = result.header
        detection.id = str(item.get("track_id") or item.get("object_id") or "")[:128]
        detection.bbox.center.position.x = (x1 + x2) / 2.0
        detection.bbox.center.position.y = (y1 + y2) / 2.0
        detection.bbox.center.theta = 0.0
        detection.bbox.size_x = x2 - x1
        detection.bbox.size_y = y2 - y1

        hypothesis = ObjectHypothesisWithPose()
        hypothesis.hypothesis.class_id = str(item.get("class") or "unknown")[:128]
        hypothesis.hypothesis.score = max(0.0, min(1.0, confidence))
        # 2D screen detections have no estimated world pose. Use an identity
        # placeholder and keep the authoritative geometry in bbox pixels.
        hypothesis.pose.pose.orientation.w = 1.0
        detection.results.append(hypothesis)
        result.detections.append(detection)
    return result

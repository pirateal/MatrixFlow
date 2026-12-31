from __future__ import annotations

import base64
import uuid
from datetime import datetime, timezone
from urllib.parse import urlparse


def validate_endpoint(endpoint: str) -> str:
    value = str(endpoint or "").strip()
    parsed = urlparse(value)
    if parsed.scheme not in {"wss", "ws"} or not parsed.hostname:
        raise ValueError("Endpoint must be a complete wss:// address.")
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError("Do not embed credentials, query parameters or fragments in the endpoint.")
    if parsed.scheme == "ws" and parsed.hostname not in {"127.0.0.1", "localhost", "::1"}:
        raise ValueError("Unencrypted ws:// is permitted only for loopback testing.")
    try:
        _ = parsed.port
    except ValueError as exc:
        raise ValueError("Endpoint contains an invalid port.") from exc
    return value


def camera_info_to_dict(message) -> dict:
    return {
        "width": int(message.width),
        "height": int(message.height),
        "distortion_model": str(message.distortion_model),
        "d": [float(value) for value in message.d],
        "k": [float(value) for value in message.k],
        "r": [float(value) for value in message.r],
        "p": [float(value) for value in message.p],
        "binning_x": int(message.binning_x),
        "binning_y": int(message.binning_y),
        "frame_id": str(message.header.frame_id),
    }


def scale_camera_info(camera_info: dict | None, target_width: int, target_height: int) -> dict | None:
    """Scale ROS CameraInfo intrinsics to the exact resized image dimensions.

    Distortion coefficients and rectification rotation are unchanged. The
    focal lengths, principal point and projection translation terms are
    scaled in pixel coordinates. Returns None for absent/invalid source
    calibration dimensions instead of emitting mismatched metadata.
    """
    if not isinstance(camera_info, dict):
        return None
    try:
        source_width = int(camera_info.get("width", 0))
        source_height = int(camera_info.get("height", 0))
        target_width = int(target_width)
        target_height = int(target_height)
    except (TypeError, ValueError, OverflowError):
        return None
    if min(source_width, source_height, target_width, target_height) <= 0:
        return None

    scale_x = target_width / float(source_width)
    scale_y = target_height / float(source_height)
    result = dict(camera_info)
    result["width"] = target_width
    result["height"] = target_height

    def scaled_array(key: str, indices: tuple[tuple[int, float], ...], expected: int) -> None:
        values = result.get(key)
        if not isinstance(values, (list, tuple)) or len(values) != expected:
            return
        try:
            clean = [float(value) for value in values]
        except (TypeError, ValueError, OverflowError):
            result.pop(key, None)
            return
        for index, factor in indices:
            clean[index] *= factor
        result[key] = clean

    # K (3x3): fx,cx scale in x; fy,cy scale in y.
    scaled_array("k", ((0, scale_x), (2, scale_x), (4, scale_y), (5, scale_y)), 9)
    # P (3x4): fx,cx,Tx scale in x; fy,cy,Ty scale in y.
    scaled_array("p", (
        (0, scale_x), (2, scale_x), (3, scale_x),
        (5, scale_y), (6, scale_y), (7, scale_y),
    ), 12)
    result["d"] = list(result.get("d", [])) if isinstance(result.get("d"), (list, tuple)) else []
    result["r"] = list(result.get("r", [])) if isinstance(result.get("r"), (list, tuple)) else []
    return result


def build_agent_frame(
    *,
    session_id: str,
    frame_id: int,
    source_topic: str,
    width: int,
    height: int,
    jpeg_bytes: bytes,
    goal: str = "Observe the camera scene and report notable changes. Do not control the robot.",
    camera_frame_id: str = "",
    source_width: int | None = None,
    source_height: int | None = None,
    stamp_sec: int | None = None,
    stamp_nanosec: int | None = None,
    camera_info: dict | None = None,
) -> dict:
    if not isinstance(jpeg_bytes, bytes) or not jpeg_bytes:
        raise ValueError("jpeg_bytes must contain an encoded JPEG image")
    if width <= 0 or height <= 0:
        raise ValueError("Image dimensions must be positive")
    if frame_id < 1:
        raise ValueError("frame_id must be a positive integer")
    metadata = {
        "schema": "matrixflow.observation.source.v1",
        "source_kind": "ros2_camera",
        "source_name": str(source_topic)[:160],
        "capture_backend": "ros2-image",
        "source_width": int(source_width if source_width is not None else width),
        "source_height": int(source_height if source_height is not None else height),
        "encoded_width": int(width),
        "encoded_height": int(height),
        "ros_topic": str(source_topic)[:256],
        "camera_frame_id": str(camera_frame_id)[:256],
        "captured_at": datetime.now(timezone.utc).isoformat(),
    }
    if stamp_sec is not None:
        metadata["stamp_sec"] = int(stamp_sec)
    if stamp_nanosec is not None:
        metadata["stamp_nanosec"] = int(stamp_nanosec)
    if camera_info is not None:
        metadata["camera_info"] = dict(camera_info)
    return {
        "type": "frame",
        "protocol": 1,
        "frame_id": int(frame_id),
        "session_id": str(session_id or uuid.uuid4()),
        "trace_id": f"{session_id}:{frame_id}",
        "source_window": f"ROS2:{str(source_topic)[:140]}",
        "source_size": [int(width), int(height)],
        "source_metadata": metadata,
        "goal": str(goal or "")[:500],
        "image": base64.b64encode(jpeg_bytes).decode("ascii"),
    }

from __future__ import annotations

import json
import math
from typing import Any


def _bounded_number_list(value: Any, limit: int) -> list[float] | None:
    if not isinstance(value, (list, tuple)) or len(value) > limit:
        return None
    try:
        result = [float(item) for item in value]
    except (TypeError, ValueError, OverflowError):
        return None
    if not all(-1.0e9 <= item <= 1.0e9 for item in result):
        return None
    return result


def _bounded_integer(value: Any, upper: int) -> int | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        numeric = float(value)
        if not math.isfinite(numeric):
            return None
        number = int(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if 0 <= number <= upper else None


def sanitize_source_metadata(metadata: Any, max_bytes: int = 12_000) -> dict[str, Any]:
    """Whitelist and bound ROS camera provenance before relaying it through workers."""
    if not isinstance(metadata, dict):
        return {}
    result: dict[str, Any] = {}
    for key, limit in (
        ("schema", 64),
        ("source_kind", 48),
        ("source_name", 160),
        ("capture_backend", 48),
        ("ros_topic", 256),
        ("camera_frame_id", 256),
        ("captured_at", 64),
    ):
        value = metadata.get(key)
        if isinstance(value, str):
            result[key] = value[:limit]

    for key in (
        "display_index", "gpu_device_index", "gpu_output_index",
        "source_width", "source_height", "encoded_width", "encoded_height",
    ):
        value = metadata.get(key)
        upper = 16384 if key.endswith("width") or key.endswith("height") else 64
        number = _bounded_integer(value, upper)
        if number is not None:
            result[key] = number

    for key in ("stamp_sec", "stamp_nanosec"):
        number = _bounded_integer(metadata.get(key), 10**12)
        if number is not None:
            result[key] = number

    camera = metadata.get("camera_info")
    if isinstance(camera, dict):
        clean: dict[str, Any] = {}
        for key in ("width", "height", "binning_x", "binning_y"):
            value = camera.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                number = int(value)
                if 0 <= number <= 16384:
                    clean[key] = number
        for key in ("distortion_model", "frame_id"):
            value = camera.get(key)
            if isinstance(value, str):
                clean[key] = value[:128]
        for key, limit in (("d", 64), ("k", 9), ("r", 9), ("p", 12)):
            values = _bounded_number_list(camera.get(key), limit)
            if values is not None:
                clean[key] = values
        if clean:
            result["camera_info"] = clean

    encoded = json.dumps(result, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    if len(encoded.encode("utf-8")) > max(256, int(max_bytes)):
        result.pop("camera_info", None)
        encoded = json.dumps(result, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    if len(encoded.encode("utf-8")) > max(256, int(max_bytes)):
        return {}
    return result

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any


SOURCE_SCHEMA = "matrixflow.observation.source.v1"

_MODE_INFO = {
    "window": ("window", "mss-window"),
    "display": ("display", "mss-display"),
    "dxgi": ("display", "dxcam-dxgi"),
    "obs": ("game_capture", "obs-websocket"),
}


def build_source_metadata(
    *,
    capture_mode: str,
    source_name: str,
    source_size: tuple[int, int],
    encoded_size: tuple[int, int],
    display_index: int | None = None,
    gpu_device_index: int | None = None,
    gpu_output_index: int | None = None,
    captured_at: str | None = None,
) -> dict[str, Any]:
    """Build the shared bounded provenance envelope for desktop/game observations."""
    mode = str(capture_mode or "").strip().casefold()
    if mode not in _MODE_INFO:
        raise ValueError(f"Unsupported capture mode: {capture_mode!r}")
    dimensions = tuple(int(value) for value in (*source_size, *encoded_size))
    if len(dimensions) != 4 or any(value <= 0 or value > 16384 for value in dimensions):
        raise ValueError("source and encoded dimensions must be between 1 and 16384 pixels")
    kind, backend = _MODE_INFO[mode]
    name = str(source_name or "").strip()
    if not name:
        raise ValueError("source_name cannot be empty")

    result: dict[str, Any] = {
        "schema": SOURCE_SCHEMA,
        "source_kind": kind,
        "source_name": name[:160],
        "capture_backend": backend,
        "captured_at": str(captured_at or datetime.now(timezone.utc).isoformat())[:64],
        "source_width": dimensions[0],
        "source_height": dimensions[1],
        "encoded_width": dimensions[2],
        "encoded_height": dimensions[3],
    }
    if mode == "display":
        if display_index is None or not 1 <= int(display_index) <= 64:
            raise ValueError("display mode requires a physical display_index from 1 to 64")
        result["display_index"] = int(display_index)
    elif mode == "dxgi":
        if gpu_device_index is None or gpu_output_index is None:
            raise ValueError("DXGI mode requires a GPU device index and output index")
        if not 0 <= int(gpu_device_index) <= 64 or not 0 <= int(gpu_output_index) <= 64:
            raise ValueError("DXGI device/output indices must be between 0 and 64")
        result["gpu_device_index"] = int(gpu_device_index)
        result["gpu_output_index"] = int(gpu_output_index)
    return result

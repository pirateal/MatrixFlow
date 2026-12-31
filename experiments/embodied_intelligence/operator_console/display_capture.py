from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import mss
from PIL import Image


@dataclass(frozen=True)
class DisplayInfo:
    index: int
    left: int
    top: int
    width: int
    height: int

    @property
    def label(self) -> str:
        return f"Display {self.index}: {self.width}x{self.height} at ({self.left},{self.top})"


def list_displays() -> list[DisplayInfo]:
    """Return physical displays. Index 1 is the first display; index 0 is MSS virtual desktop."""
    with mss.mss() as capture:
        return [
            DisplayInfo(
                index=index,
                left=int(monitor["left"]),
                top=int(monitor["top"]),
                width=int(monitor["width"]),
                height=int(monitor["height"]),
            )
            for index, monitor in enumerate(capture.monitors)
            if index > 0 and int(monitor["width"]) > 0 and int(monitor["height"]) > 0
        ]


def display_region(capture: Any, display_index: int) -> dict[str, int]:
    monitors = capture.monitors
    if not isinstance(display_index, int) or display_index <= 0 or display_index >= len(monitors):
        raise ValueError(
            f"Display index {display_index!r} is unavailable; detected {max(0, len(monitors) - 1)} physical display(s)."
        )
    monitor = monitors[display_index]
    return {key: int(monitor[key]) for key in ("left", "top", "width", "height")}


def capture_display(capture: Any, display_index: int, max_width: int = 1600) -> tuple[Image.Image, dict]:
    """Capture one complete display. This captures pixels, not a minimised window surface."""
    region = display_region(capture, display_index)
    shot = capture.grab(region)
    image = Image.frombytes("RGB", shot.size, shot.rgb)
    original_size = image.size
    if max_width > 0 and image.width > max_width:
        height = max(1, round(image.height * max_width / image.width))
        image = image.resize((max_width, height), Image.Resampling.LANCZOS)
    metadata = {
        "display_index": display_index,
        "display_size": [original_size[0], original_size[1]],
        "captured_at_monotonic": time.monotonic(),
    }
    return image, metadata


class FrameHealth:
    """Conservative diagnostics; unchanged frames are warnings, not proof of a frozen game."""

    def __init__(self, black_threshold: float = 2.0, unchanged_threshold: float = 0.15):
        self.black_threshold = float(black_threshold)
        self.unchanged_threshold = float(unchanged_threshold)
        self._previous: Image.Image | None = None
        self._unchanged_count = 0

    def inspect(self, image: Image.Image) -> dict:
        sample = image.convert("L").resize((32, 18), Image.Resampling.BILINEAR)
        values = list(sample.getdata())
        mean = sum(values) / max(1, len(values))
        variance = sum((value - mean) ** 2 for value in values) / max(1, len(values))
        difference = None
        if self._previous is not None:
            old = self._previous
            difference = sum(abs(a - b) for a, b in zip(values, old.getdata())) / max(1, len(values))
            if difference <= self.unchanged_threshold:
                self._unchanged_count += 1
            else:
                self._unchanged_count = 0
        self._previous = sample
        if mean <= self.black_threshold and variance <= 1.0:
            state = "BLACK_FRAME"
        elif self._unchanged_count >= 5:
            state = "UNCHANGED_FRAMES"
        else:
            state = "OK"
        return {
            "state": state,
            "mean_luminance": round(mean, 2),
            "luminance_stddev": round(variance ** 0.5, 2),
            "mean_frame_difference": None if difference is None else round(difference, 3),
            "unchanged_frame_count": self._unchanged_count,
        }

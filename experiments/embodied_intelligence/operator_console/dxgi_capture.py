from __future__ import annotations

import importlib
import re
from dataclasses import dataclass
from typing import Any

from PIL import Image


@dataclass(frozen=True)
class DxcamDevice:
    index: int
    name: str
    dedicated_vram_mb: int | None = None
    vendor_id: int | None = None


@dataclass(frozen=True)
class DxcamOutput:
    device_index: int
    output_index: int
    width: int
    height: int
    rotation: int
    primary: bool

    @property
    def label(self) -> str:
        return (
            f"GPU {self.device_index} / Output {self.output_index} — "
            f"{self.width}x{self.height}, rotation {self.rotation}°, "
            f"{'primary' if self.primary else 'secondary'}"
        )


@dataclass(frozen=True)
class DxcamInventory:
    devices: tuple[DxcamDevice, ...]
    outputs: tuple[DxcamOutput, ...]
    raw_devices: str
    raw_outputs: str


def parse_dxcam_inventory(device_text: str, output_text: str) -> DxcamInventory:
    """Parse DXcam's documented device_info()/output_info() text format."""
    devices = []
    outputs = []
    for match in re.finditer(
        r"Device\[(\d+)\]:<Device Name:(.*?) Dedicated VRAM:(\d+)Mb VendorId:(\d+)>",
        str(device_text),
        re.IGNORECASE,
    ):
        devices.append(DxcamDevice(
            index=int(match.group(1)),
            name=match.group(2).strip(),
            dedicated_vram_mb=int(match.group(3)),
            vendor_id=int(match.group(4)),
        ))
    for match in re.finditer(
        r"Device\[(\d+)\]\s+Output\[(\d+)\]:\s+Res:\((\d+),\s*(\d+)\)\s+Rot:(-?\d+)\s+Primary:(True|False)",
        str(output_text),
        re.IGNORECASE,
    ):
        outputs.append(DxcamOutput(
            device_index=int(match.group(1)),
            output_index=int(match.group(2)),
            width=int(match.group(3)),
            height=int(match.group(4)),
            rotation=int(match.group(5)),
            primary=match.group(6).casefold() == "true",
        ))
    if not devices:
        raise ValueError("DXcam did not report a device in its documented device_info() format.")
    if not outputs:
        raise ValueError("DXcam did not report any monitor outputs in its documented output_info() format.")
    device_ids = {device.index for device in devices}
    if any(output.device_index not in device_ids for output in outputs):
        raise ValueError("DXcam output information refers to an unknown graphics device.")
    return DxcamInventory(tuple(devices), tuple(outputs), str(device_text), str(output_text))


def _load_dxcam():
    try:
        return importlib.import_module("dxcam")
    except ImportError as exc:
        raise RuntimeError(
            "DXcam is optional. Activate the operator console .venv and run "
            "'python -m pip install -r requirements-dxgi.txt'."
        ) from exc


def discover_dxgi_outputs() -> DxcamInventory:
    dxcam = _load_dxcam()
    return parse_dxcam_inventory(dxcam.device_info(), dxcam.output_info())


class DxcamCapture:
    """Explicit GPU/output capture via DXGI Desktop Duplication.

    This captures a display output, not a minimised window's private render surface.
    """

    def __init__(self, device_index: int, output_index: int, target_fps: int = 30):
        self.device_index = int(device_index)
        self.output_index = int(output_index)
        self.target_fps = max(1, min(120, int(target_fps)))
        self.camera: Any = None
        self.output: DxcamOutput | None = None

    def open(self) -> None:
        dxcam = _load_dxcam()
        inventory = parse_dxcam_inventory(dxcam.device_info(), dxcam.output_info())
        matches = [
            output for output in inventory.outputs
            if output.device_index == self.device_index and output.output_index == self.output_index
        ]
        if not matches:
            raise ValueError(
                f"GPU {self.device_index}, output {self.output_index} was not reported by DXcam."
            )
        self.output = matches[0]
        self.camera = dxcam.create(
            device_idx=self.device_index,
            output_idx=self.output_index,
            output_color="BGRA",
            processor_backend="numpy",
            backend="dxgi",
        )
        try:
            self.camera.start(target_fps=self.target_fps)
        except Exception:
            try:
                self.camera.release()
            finally:
                self.camera = None
            raise

    def capture(self, max_width: int = 1600, new_frame_only: bool = False) -> Image.Image | None:
        if self.camera is None:
            raise RuntimeError("DXcam capture is not open.")
        frame = self.camera.grab(new_frame_only=bool(new_frame_only))
        if frame is None:
            return None
        try:
            import numpy as np
            array = np.asarray(frame)
            if array.ndim != 3 or array.shape[2] not in (3, 4):
                raise ValueError(f"Unexpected DXcam frame shape: {getattr(array, 'shape', None)}")
            if array.shape[2] == 4:
                rgb = array[:, :, 2::-1].copy()
            else:
                rgb = array[:, :, ::-1].copy()
            image = Image.fromarray(rgb, mode="RGB")
        except Exception as exc:
            raise RuntimeError("Could not convert the DXcam frame to an RGB image.") from exc
        if max_width > 0 and image.width > max_width:
            target_height = max(1, round(image.height * max_width / image.width))
            image = image.resize((max_width, target_height), Image.Resampling.LANCZOS)
        return image

    def close(self) -> None:
        camera, self.camera = self.camera, None
        if camera is not None:
            try:
                camera.stop()
            except Exception:
                pass
            try:
                camera.release()
            except Exception:
                pass

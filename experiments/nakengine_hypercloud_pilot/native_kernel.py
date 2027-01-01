"""ctypes binding for the bounded native NakEngine Mandelbrot tile kernel."""
from __future__ import annotations
import ctypes
import hashlib
import os

_LIBRARY_PATH = os.environ.get("MATRIXFLOW_NAKENGINE_NATIVE_LIB")
if not _LIBRARY_PATH:
    raise RuntimeError("MATRIXFLOW_NAKENGINE_NATIVE_LIB is required for the native kernel")

_LIBRARY = ctypes.CDLL(_LIBRARY_PATH)
_KERNEL = _LIBRARY.nakengine_mandelbrot_tile
_BYTE_PTR = ctypes.POINTER(ctypes.c_uint8)
_U64_PTR = ctypes.POINTER(ctypes.c_uint64)
_KERNEL.argtypes = [ctypes.c_int] * 7 + [_BYTE_PTR, _U64_PTR]
_KERNEL.restype = ctypes.c_int


def mandelbrot_tile_native(payload: dict) -> dict:
    full_width = payload.get("full_width")
    full_height = payload.get("full_height")
    x0 = payload.get("x0")
    y0 = payload.get("y0")
    width = payload.get("width")
    height = payload.get("height")
    max_iter = payload.get("max_iter", 100)
    values = (full_width, full_height, x0, y0, width, height, max_iter)
    if any(type(value) is not int for value in values):
        raise ValueError("Mandelbrot tile dimensions and coordinates must be integers")
    if not (
        1 <= full_width <= 2048 and 1 <= full_height <= 2048
        and 0 <= x0 < full_width and 0 <= y0 < full_height
        and 1 <= width <= 256 and 1 <= height <= 256
        and x0 + width <= full_width and y0 + height <= full_height
        and 1 <= max_iter <= 1000
    ):
        raise ValueError("Mandelbrot tile is outside bounded execution limits")

    output = (ctypes.c_uint8 * (width * height))()
    iterations = ctypes.c_uint64()
    status = _KERNEL(
        full_width, full_height, x0, y0, width, height, max_iter,
        output, ctypes.byref(iterations),
    )
    if status != 0:
        raise RuntimeError(f"native Mandelbrot kernel rejected tile (status={status})")
    raw = bytes(output)
    return {
        "width": width,
        "height": height,
        "pixels": width * height,
        "pixel_iterations": iterations.value,
        "sha256": hashlib.sha256(raw).hexdigest(),
        "backend": "native-cpp",
    }

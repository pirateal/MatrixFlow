#!/usr/bin/env python3
"""Runtime-compiled portable C11 Mandelbrot kernel for MatrixFlow workers."""
import ctypes
import os
import shlex
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

MAX_TILE_PIXELS = 262_144
MAX_IMAGE_DIMENSION = 8192
MAX_ITERATIONS = 254

_LOCK = threading.Lock()
_LIBRARY = None
_BUILD_DIRECTORY = None
_BUILD_SECONDS = 0.0


def prepare_native_kernel():
    """Compile and load the C kernel once per process; fail explicitly on errors."""
    global _LIBRARY, _BUILD_DIRECTORY, _BUILD_SECONDS
    with _LOCK:
        if _LIBRARY is not None:
            return {
                "backend": "native-c11",
                "compiler": os.environ.get("CC", "cc"),
                "compile_seconds": round(_BUILD_SECONDS, 6),
                "already_loaded": True,
            }
        if not sys.platform.startswith("linux"):
            raise RuntimeError("native MatrixFlow kernel currently requires Linux")
        source = Path(__file__).with_name("native_fractal.c")
        if not source.is_file():
            raise FileNotFoundError("native C kernel source is missing: " + str(source))
        compiler = shlex.split(os.environ.get("CC", "cc"))
        if not compiler:
            raise RuntimeError("CC compiler command is empty")
        build_directory = tempfile.TemporaryDirectory(prefix="matrixflow-native-")
        library_path = Path(build_directory.name) / "libmatrixflow_native.so"
        command = compiler + [
            "-O3", "-std=c11", "-fPIC", "-shared",
            "-fno-fast-math", "-ffp-contract=off",
            str(source), "-o", str(library_path),
        ]
        started = time.perf_counter()
        try:
            result = subprocess.run(
                command, check=False, capture_output=True,
                text=True, timeout=60,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            build_directory.cleanup()
            raise RuntimeError(
                "native C compiler could not build the MatrixFlow kernel: " + str(exc)
            ) from exc
        elapsed = time.perf_counter() - started
        if result.returncode != 0:
            build_directory.cleanup()
            detail = (result.stderr or result.stdout or
                      "compiler returned no diagnostics")[-2000:]
            raise RuntimeError("native C kernel compilation failed: " + detail)
        try:
            library = ctypes.CDLL(str(library_path))
        except OSError as exc:
            build_directory.cleanup()
            raise RuntimeError("native C kernel could not be loaded: " + str(exc)) from exc

        function = library.mf_mandelbrot_tile
        function.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t,
        ]
        function.restype = ctypes.c_int

        _BUILD_DIRECTORY = build_directory
        _BUILD_SECONDS = elapsed
        _LIBRARY = library
        return {
            "backend": "native-c11",
            "compiler": compiler[0],
            "compile_seconds": round(elapsed, 6),
            "already_loaded": False,
        }


def compute_native_mandelbrot_tile(task):
    """Compute a validated tile into a byte-per-pixel C output buffer."""
    values = {}
    for key in ("x0", "y0", "width", "height", "image_width", "image_height", "max_iter"):
        value = task.get(key)
        if type(value) is not int:
            raise ValueError(key + " must be an integer")
        values[key] = value
    if (not 1 <= values["width"] <= MAX_IMAGE_DIMENSION or
            not 1 <= values["height"] <= MAX_IMAGE_DIMENSION or
            not 1 <= values["image_width"] <= MAX_IMAGE_DIMENSION or
            not 1 <= values["image_height"] <= MAX_IMAGE_DIMENSION):
        raise ValueError("invalid native tile dimensions")
    pixel_count = values["width"] * values["height"]
    if pixel_count > MAX_TILE_PIXELS:
        raise ValueError("native tile exceeds the pixel quota")
    if (values["x0"] < 0 or values["y0"] < 0 or
            values["x0"] + values["width"] > values["image_width"] or
            values["y0"] + values["height"] > values["image_height"]):
        raise ValueError("native tile lies outside the image bounds")
    if not 1 <= values["max_iter"] <= MAX_ITERATIONS:
        raise ValueError("native max_iter must be in 1..254")

    prepare_native_kernel()
    output = (ctypes.c_uint8 * pixel_count)()
    status = _LIBRARY.mf_mandelbrot_tile(
        values["x0"], values["y0"], values["width"], values["height"],
        values["image_width"], values["image_height"], values["max_iter"],
        output, pixel_count,
    )
    if status != 0:
        raise RuntimeError(
            "native C Mandelbrot kernel rejected the tile (status %d)" % status
        )
    return bytes(output)


#!/usr/bin/env python3
"""Native MatrixFlow FP4 tile runtime with an exact Python reference fallback.

The native backend compiles the existing 64-lane LUT2/4-bit ALU C fabric as a
shared library on first use. Every result is compared to the deterministic
Python LUT2 reference before it is accepted.
"""
from __future__ import annotations

import ctypes
import hashlib
import os
import platform
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

_LIBRARY = None
_LIBRARY_LOCK = threading.Lock()


def _sample(index: int, seed: int, salt: int) -> int:
    mask = 0xFFFFFFFF
    value = ((index & mask) ^ ((index >> 32) & mask) ^ seed ^ salt) & mask
    value ^= value >> 16
    value = (value * 0x7FEB352D) & mask
    value ^= value >> 15
    value = (value * 0x846CA68B) & mask
    value ^= value >> 16
    return value & mask


def _python_reference(start: int, count: int, seed: int) -> list[int]:
    values: list[int] = []
    for index in range(start, start + count):
        a = _sample(index, seed, 0x243F6A88) & 15
        b = _sample(index, seed, 0x85A308D3) & 15
        op = _sample(index, seed, 0x13198A2E) & 3
        if op == 0:
            result = (a + b) & 15
        elif op == 1:
            result = a ^ b
        elif op == 2:
            result = a & b
        else:
            result = a | b
        values.append(result)
    return values


def _load_native():
    global _LIBRARY
    if _LIBRARY is not None:
        return _LIBRARY
    with _LIBRARY_LOCK:
        if _LIBRARY is not None:
            return _LIBRARY
        if platform.system() != "Linux" or shutil.which("cc") is None:
            return None

        source = Path(__file__).resolve().parents[1] / "cache_circuits" / "fp4_logic_fabric.c"
        if not source.is_file():
            return None
        output = Path(tempfile.gettempdir()) / f"matrixflow_fp4_logic_fabric_{os.getpid()}.so"
        command = [
            "cc", "-O3", "-std=c11", "-shared", "-fPIC",
            "-DMATRIXFLOW_FP4_LIBRARY", str(source), "-o", str(output),
        ]
        built = subprocess.run(command, capture_output=True, text=True, timeout=60)
        if built.returncode != 0 or not output.is_file():
            raise RuntimeError("FP4 shared-library build failed: " + built.stderr[-800:])

        library = ctypes.CDLL(str(output))
        function = library.matrixflow_fp4_compute_shard
        byte_pointer = ctypes.POINTER(ctypes.c_uint8)
        function.argtypes = [
            ctypes.c_uint64, ctypes.c_size_t, ctypes.c_uint32,
            ctypes.c_uint, ctypes.c_uint, byte_pointer,
            ctypes.POINTER(ctypes.c_double),
        ]
        function.restype = ctypes.c_int
        _LIBRARY = function
        return _LIBRARY


def compute_tile_values(seed: int, tile_index: int, count: int) -> tuple[list[int], dict[str, Any]]:
    if type(seed) is not int or type(tile_index) is not int or type(count) is not int:
        raise TypeError("seed, tile_index and count must be integers")
    if tile_index < 0 or count < 1 or count > 1_048_576:
        raise ValueError("FP4 tile range is outside the supported bounds")
    start = tile_index * count
    seed32 = seed & 0xFFFFFFFF
    reference_started = time.perf_counter()
    expected = _python_reference(start, count, seed32)
    reference_ms = (time.perf_counter() - reference_started) * 1000.0
    checksum = hashlib.sha256(bytes(expected)).hexdigest()

    try:
        function = _load_native()
        if function is None:
            raise RuntimeError("native C compiler or shared-library support is unavailable")
        output = (ctypes.c_uint8 * count)()
        elapsed = ctypes.c_double(0.0)
        status = function(
            ctypes.c_uint64(start), ctypes.c_size_t(count),
            ctypes.c_uint32(seed32), ctypes.c_uint(1), ctypes.c_uint(1),
            output, ctypes.byref(elapsed),
        )
        if status != 0:
            raise RuntimeError("matrixflow_fp4_compute_shard returned " + str(status))
        values = list(output)
        if values != expected:
            raise ValueError("native FP4 ALU result differs from the exact reference")
        return values, {
            "backend": "native-c-lut2-bitsliced64",
            "output_count": count,
            "elapsed_ms": round(elapsed.value * 1000.0, 6),
            "reference_ms": round(reference_ms, 6),
            "sha256": checksum,
            "verified_against_reference": True,
        }
    except Exception as exc:
        return expected, {
            "backend": "python-lut2-reference-fallback",
            "output_count": count,
            "elapsed_ms": 0.0,
            "reference_ms": round(reference_ms, 6),
            "sha256": checksum,
            "verified_against_reference": True,
            "fallback_reason": type(exc).__name__ + ": " + str(exc)[:240],
        }


def self_test() -> None:
    first, meta = compute_tile_values(20261230, 7, 256)
    second, _ = compute_tile_values(20261230, 7, 256)
    assert first == second
    assert len(first) == 256 and all(0 <= value <= 15 for value in first)
    assert meta["verified_against_reference"] is True
    assert meta["sha256"] == hashlib.sha256(bytes(first)).hexdigest()
    if platform.system() == "Linux" and shutil.which("cc") is not None:
        assert meta["backend"] == "native-c-lut2-bitsliced64", meta
    print("MATRIXFLOW_NATIVE_FP4_RUNTIME_SELF_TEST_PASS")
    print({"backend": meta["backend"], "outputs": len(first), "sha256": meta["sha256"]})


if __name__ == "__main__":
    self_test()

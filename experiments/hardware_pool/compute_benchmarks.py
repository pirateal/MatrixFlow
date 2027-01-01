"""Deterministic, bounded CPU workloads for MatrixFlow distributed qualification.

Inputs are compact task descriptors. Workers generate fixtures locally and
return result digests/checksums rather than shipping large input/output arrays.
All algorithms use Python's standard library and are CPU-first on x86-64/ARM64.
"""
from __future__ import annotations

import base64
import hashlib
import math
import random
import struct
import time
import zlib
from typing import Any

COMPUTE_CAPABILITIES = (
    "compute.fp4_vector",
    "compute.fp8_vector",
    "compute.int32_gemm",
    "compute.mandelbrot_tile",
    "compute.sha256",
    "compute.memory_scan",
    "compute.prime_sieve",
    "compute.sort",
    "compute.monte_carlo",
    "compute.truth_table",
    "compute.cache_layout",
    "compute.cellular_lattice",
    "image.fractal_tile",
)


def _integer(payload: dict, name: str, low: int, high: int) -> int:
    value = payload.get(name)
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{name} must be an integer in {low}..{high}")
    return value


def _seed(payload: dict) -> int:
    return _integer(payload, "seed", 0, 0x7FFFFFFF)


def _fp4_values(length: int, seed: int, operation: str) -> tuple[dict, int]:
    if operation not in ("add", "xor"):
        raise ValueError("FP4 operation must be add or xor")
    packed = bytearray((length + 1) // 2)
    total = carry_count = 0
    for i in range(length):
        a = (i * 17 + seed * 3 + (i >> 4)) & 15
        b = (i * 29 + seed * 7 + (i >> 3)) & 15
        if operation == "add":
            value = (a + b) & 15
            carry_count += int(a + b > 15)
        else:
            value = a ^ b
        total += value
        byte_index = i >> 1
        if i & 1:
            packed[byte_index] |= value
        else:
            packed[byte_index] = value << 4
    return {
        "operation": operation,
        "cells": length,
        "sha256": hashlib.sha256(packed).hexdigest(),
        "sum": total,
        "carry_count": carry_count,
        "packed_bytes": len(packed),
    }, length


def _fp8_values(length: int, seed: int, operation: str) -> tuple[dict, int]:
    """Same deterministic 4-bit input symbols as FP4, retained in byte cells.

    FP4 wraps addition to four bits and packs two outputs per byte.
    FP8 keeps the carry in an eight-bit cell. This is a MatrixFlow
    bit-width/container comparison, not an IEEE E4M3/E5M2 floating-point test.
    """
    if operation not in ("add", "xor"):
        raise ValueError("FP8 operation must be add or xor")
    output = bytearray(length)
    total = carry_count = 0
    for index in range(length):
        left = (index * 17 + seed * 3 + (index >> 4)) & 15
        right = (index * 29 + seed * 7 + (index >> 3)) & 15
        if operation == "add":
            value = left + right
            carry_count += int(value > 15)
        else:
            value = left ^ right
        output[index] = value
        total += value
    return {
        "operation": operation,
        "cells": length,
        "sha256": hashlib.sha256(output).hexdigest(),
        "sum": total,
        "carry_count": carry_count,
        "packed_bytes": len(output),
    }, length


def _gemm_inputs(size: int, seed: int) -> tuple[list[int], list[int]]:
    a = [((i * 13 + k * 7 + seed * 3) % 17) - 8
         for i in range(size) for k in range(size)]
    b = [((k * 11 + j * 5 + seed * 7) % 17) - 8
         for k in range(size) for j in range(size)]
    return a, b


def _gemm_fast(size: int, seed: int) -> tuple[dict, int]:
    a, b = _gemm_inputs(size, seed)
    c = [0] * (size * size)
    for i in range(size):
        row = i * size
        for k in range(size):
            av = a[row + k]
            if av:
                brow = k * size
                for j in range(size):
                    c[row + j] += av * b[brow + j]
    raw = bytearray()
    checksum = 0
    for value in c:
        raw.extend(struct.pack("<i", value))
        checksum += value
    return {
        "size": size,
        "elements": size * size,
        "sha256": hashlib.sha256(raw).hexdigest(),
        "sum": checksum,
        "minimum": min(c),
        "maximum": max(c),
    }, size ** 3 * 2


def _gemm_reference(size: int, seed: int) -> dict:
    """Independent i-j-k dot-product reference (different loop ordering)."""
    a, b = _gemm_inputs(size, seed)
    raw = bytearray()
    checksum = 0
    minimum = None
    maximum = None
    for i in range(size):
        for j in range(size):
            value = 0
            for k in range(size):
                value += a[i * size + k] * b[k * size + j]
            raw.extend(struct.pack("<i", value))
            checksum += value
            minimum = value if minimum is None else min(minimum, value)
            maximum = value if maximum is None else max(maximum, value)
    return {
        "size": size,
        "elements": size * size,
        "sha256": hashlib.sha256(raw).hexdigest(),
        "sum": checksum,
        "minimum": minimum,
        "maximum": maximum,
    }


def _mandelbrot_pixels(
    x0: int, y0: int, width: int, height: int,
    image_width: int, image_height: int, max_iter: int,
) -> bytes:
    pixels = bytearray(width * height)
    cursor = 0
    for y in range(y0, y0 + height):
        cy = (y / image_height) * 2.0 - 1.0
        for x in range(x0, x0 + width):
            cx = (x / image_width) * 3.5 - 2.5
            zx = zy = 0.0
            iteration = 0
            while zx * zx + zy * zy <= 4.0 and iteration < max_iter:
                zx, zy = zx * zx - zy * zy + cx, 2.0 * zx * zy + cy
                iteration += 1
            pixels[cursor] = iteration & 255
            cursor += 1
    return bytes(pixels)


def _mandelbrot_output(payload: dict) -> tuple[dict, int]:
    image_width = _integer(payload, "image_width", 1, 2048)
    image_height = _integer(payload, "image_height", 1, 2048)
    x0 = _integer(payload, "x0", 0, image_width - 1)
    y0 = _integer(payload, "y0", 0, image_height - 1)
    width = _integer(payload, "width", 1, 2048)
    height = _integer(payload, "height", 1, 2048)
    max_iter = _integer(payload, "max_iter", 1, 512)
    if x0 + width > image_width or y0 + height > image_height:
        raise ValueError("Mandelbrot tile exceeds image boundaries")
    if width * height > 65536:
        raise ValueError("Mandelbrot tile exceeds 65536 pixels")
    pixels = _mandelbrot_pixels(
        x0, y0, width, height, image_width, image_height, max_iter
    )
    return {
        "tile": [x0, y0, width, height],
        "pixels": len(pixels),
        "sha256": hashlib.sha256(pixels).hexdigest(),
        "sum": sum(pixels),
        "maximum": max(pixels, default=0),
    }, width * height * max_iter



def _fractal_tile_output(payload: dict) -> tuple[dict, int]:
    """Return a bounded grayscale Mandelbrot tile for controller-side PNG assembly."""
    image_width = _integer(payload, "image_width", 1, 2048)
    image_height = _integer(payload, "image_height", 1, 2048)
    x0 = _integer(payload, "x0", 0, image_width - 1)
    y0 = _integer(payload, "y0", 0, image_height - 1)
    width = _integer(payload, "width", 1, 128)
    height = _integer(payload, "height", 1, 128)
    max_iter = _integer(payload, "max_iter", 1, 255)
    if x0 + width > image_width or y0 + height > image_height:
        raise ValueError("fractal tile exceeds image boundaries")
    pixels = _mandelbrot_pixels(
        x0, y0, width, height, image_width, image_height, max_iter
    )
    return {
        "tile": [x0, y0, width, height],
        "max_iter": max_iter,
        "pixel_count": len(pixels),
        "pixel_sha256": hashlib.sha256(pixels).hexdigest(),
        "pixels_b64": base64.b64encode(pixels).decode("ascii"),
    }, width * height * max_iter


def _sha256_output(payload: dict) -> tuple[dict, int]:
    size_mib = _integer(payload, "size_mib", 1, 64)
    seed = _seed(payload)
    size_bytes = size_mib * 1024 * 1024
    block = bytes((i * 37 + seed * 13 + 11) & 255 for i in range(65536))
    digest = hashlib.sha256()
    remaining = size_bytes
    while remaining:
        part = block[:min(len(block), remaining)]
        digest.update(part)
        remaining -= len(part)
    return {
        "size_bytes": size_bytes,
        "sha256": digest.hexdigest(),
        "block_bytes": len(block),
    }, size_bytes


def _memory_scan_output(payload: dict) -> tuple[dict, int]:
    size_mib = _integer(payload, "size_mib", 1, 64)
    passes = _integer(payload, "passes", 1, 8)
    seed = _seed(payload)
    size_bytes = size_mib * 1024 * 1024
    pattern = bytes((i * 19 + seed * 23 + 7) & 255 for i in range(65536))
    buffer = bytearray((pattern * ((size_bytes + len(pattern) - 1) // len(pattern)))[:size_bytes])
    checksum = 0
    for _ in range(passes):
        subtotal = 0
        for offset in range(0, size_bytes, 64):
            subtotal += buffer[offset]
        checksum = (checksum + subtotal) & 0xFFFFFFFFFFFFFFFF
    return {
        "size_bytes": size_bytes,
        "passes": passes,
        "bytes_scanned": size_bytes * passes,
        "sample_stride_bytes": 64,
        "checksum": checksum,
        "sha256": hashlib.sha256(buffer).hexdigest(),
    }, size_bytes * passes


def _prime_sieve_output(payload: dict) -> tuple[dict, int]:
    limit = _integer(payload, "limit", 100, 5_000_000)
    sieve = bytearray(b"\x01") * (limit + 1)
    sieve[0:2] = b"\x00\x00"
    for prime in range(2, math.isqrt(limit) + 1):
        if sieve[prime]:
            start = prime * prime
            count = ((limit - start) // prime) + 1
            sieve[start:limit + 1:prime] = b"\x00" * count
    digest = hashlib.sha256()
    count = total = last = 0
    for value, is_prime in enumerate(sieve):
        if is_prime:
            digest.update(struct.pack("<I", value))
            count += 1
            total += value
            last = value
    return {
        "limit": limit,
        "prime_count": count,
        "sum": total,
        "largest": last,
        "sha256": digest.hexdigest(),
    }, limit * max(1, math.log(max(limit, 2)))


def _sort_output(payload: dict) -> tuple[dict, int]:
    count = _integer(payload, "count", 1, 500_000)
    seed = _seed(payload)
    state = (seed ^ 0xA5A5A5A5) & 0xFFFFFFFF
    values = []
    for _ in range(count):
        state = (1664525 * state + 1013904223) & 0xFFFFFFFF
        values.append(state)
    values.sort()
    digest = hashlib.sha256()
    checksum = 0
    block = bytearray()
    for value in values:
        block.extend(struct.pack("<I", value))
        checksum += value
        if len(block) >= 65536:
            digest.update(block)
            block.clear()
    if block:
        digest.update(block)
    return {
        "count": count,
        "sha256": digest.hexdigest(),
        "sum": checksum,
        "minimum": values[0],
        "maximum": values[-1],
    }, count * max(1, math.log2(max(count, 2)))


def _monte_carlo_output(payload: dict) -> tuple[dict, int]:
    samples = _integer(payload, "samples", 1, 5_000_000)
    seed = _seed(payload)
    state = (seed ^ 0x9E3779B9) & 0xFFFFFFFF
    inside = 0
    for _ in range(samples):
        state ^= (state << 13) & 0xFFFFFFFF
        state ^= state >> 17
        state ^= (state << 5) & 0xFFFFFFFF
        x = (state & 0xFFFFFF) / 16777216.0
        state ^= (state << 13) & 0xFFFFFFFF
        state ^= state >> 17
        state ^= (state << 5) & 0xFFFFFFFF
        y = (state & 0xFFFFFF) / 16777216.0
        inside += int(x * x + y * y <= 1.0)
    return {
        "samples": samples,
        "inside": inside,
        "pi_estimate": 4.0 * inside / samples,
    }, samples * 2


def _truth_table_output(payload: dict) -> tuple[dict, int]:
    function_id = _integer(payload, "function_id", 0, 15)
    repeats = _integer(payload, "repeats", 1, 1_000_000)
    # Four-bit truth-table ID selects one of the 16 Boolean functions.
    counts = [0, 0]
    digest = hashlib.sha256()
    block = bytearray()
    for repeat in range(repeats):
        for a in range(16):
            for b in range(16):
                bit_a = (a >> (repeat & 3)) & 1
                bit_b = (b >> ((repeat >> 2) & 3)) & 1
                index = (bit_a << 1) | bit_b
                value = (function_id >> index) & 1
                counts[value] += 1
                block.append(value)
                if len(block) >= 65536:
                    digest.update(block)
                    block.clear()
    if block:
        digest.update(block)
    return {
        "function_id": function_id,
        "evaluations": repeats * 256,
        "zero_count": counts[0],
        "one_count": counts[1],
        "sha256": digest.hexdigest(),
    }, repeats * 256



def _cache_layout_output(payload: dict) -> tuple[dict, int]:
    """Compare deterministic linear, tiled and cache-line-interleaved walks.

    This is an access-pattern/working-set experiment. Python does not expose
    portable hardware cache-miss counters, so the result never claims to
    measure actual L1/L2/L3 hits or misses.
    """
    size_bytes = _integer(payload, "size_bytes", 4096, 4 * 1024 * 1024)
    passes = _integer(payload, "passes", 1, 3)
    seed = _seed(payload)
    traversal = payload.get("traversal")
    if traversal not in ("linear", "tiled", "line_interleaved"):
        raise ValueError("traversal must be linear, tiled or line_interleaved")
    pattern = bytes((index * 37 + seed * 13 + 11) & 255 for index in range(65536))
    buffer = bytearray((pattern * ((size_bytes + len(pattern) - 1) // len(pattern)))[:size_bytes])
    digest = hashlib.sha256()
    checksum = 0
    for _ in range(passes):
        if traversal == "linear":
            digest.update(buffer)
            checksum += sum(buffer)
        elif traversal == "tiled":
            for offset in range(0, size_bytes, 4096):
                block = buffer[offset:offset + 4096]
                digest.update(block)
                checksum += sum(block)
        else:
            for lane in range(64):
                block = bytes(buffer[index] for index in range(lane, size_bytes, 64))
                digest.update(block)
                checksum += sum(block)
    return {
        "working_set_bytes": size_bytes,
        "passes": passes,
        "traversal": traversal,
        "bytes_touched": size_bytes * passes,
        "checksum": checksum,
        "traversal_sha256": digest.hexdigest(),
        "buffer_sha256": hashlib.sha256(buffer).hexdigest(),
    }, size_bytes * passes


def _cellular_lattice_output(payload: dict) -> tuple[dict, int]:
    """Bounded 2D Conway Life evolution with a dead, non-wrapping boundary."""
    width = _integer(payload, "width", 8, 128)
    height = _integer(payload, "height", 8, 128)
    generations = _integer(payload, "generations", 1, 64)
    seed = _seed(payload)
    board = [
        bytearray(1 if ((x * 13 + y * 7 + seed * 3) % 11) < 5 else 0
                  for x in range(width))
        for y in range(height)
    ]
    for _ in range(generations):
        next_board = [bytearray(width) for _ in range(height)]
        for y in range(height):
            for x in range(width):
                neighbours = 0
                for dy in (-1, 0, 1):
                    ny = y + dy
                    if not 0 <= ny < height:
                        continue
                    for dx in (-1, 0, 1):
                        nx = x + dx
                        if (dx or dy) and 0 <= nx < width:
                            neighbours += board[ny][nx]
                alive = board[y][x]
                next_board[y][x] = int(neighbours == 3 or (alive and neighbours == 2))
        board = next_board
    raw = b"".join(board)
    return {
        "width": width,
        "height": height,
        "generations": generations,
        "alive_cells": sum(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "boundary": "dead",
    }, width * height * generations * 9


def execute_compute_task(task: dict) -> dict:
    """Execute one allowlisted workload and return compact, timed evidence."""
    if not isinstance(task, dict):
        raise ValueError("task must be an object")
    capability = task.get("capability")
    payload = task.get("payload", {})
    if capability not in COMPUTE_CAPABILITIES:
        raise PermissionError("compute capability is not allowlisted")
    if not isinstance(payload, dict):
        raise ValueError("payload must be an object")
    started = time.time()
    clock = time.perf_counter()
    kernels = {
        "compute.fp4_vector": lambda: _fp4_values(
            _integer(payload, "length", 1, 1_048_576),
            _seed(payload), payload.get("operation"),
        ),
        "compute.fp8_vector": lambda: _fp8_values(
            _integer(payload, "length", 1, 1_048_576),
            _seed(payload), payload.get("operation"),
        ),
        "compute.int32_gemm": lambda: _gemm_fast(
            _integer(payload, "size", 8, 192), _seed(payload)
        ),
        "compute.mandelbrot_tile": lambda: _mandelbrot_output(payload),
        "compute.sha256": lambda: _sha256_output(payload),
        "compute.memory_scan": lambda: _memory_scan_output(payload),
        "compute.prime_sieve": lambda: _prime_sieve_output(payload),
        "compute.sort": lambda: _sort_output(payload),
        "compute.monte_carlo": lambda: _monte_carlo_output(payload),
        "compute.truth_table": lambda: _truth_table_output(payload),
        "compute.cache_layout": lambda: _cache_layout_output(payload),
        "compute.cellular_lattice": lambda: _cellular_lattice_output(payload),
        "image.fractal_tile": lambda: _fractal_tile_output(payload),
    }
    output, work_units = kernels[capability]()
    return {
        "status": "success",
        "output": output,
        "compute_seconds": round(time.perf_counter() - clock, 6),
        "started_at": started,
        "finished_at": time.time(),
        "work_units": int(work_units),
    }


def reference_compute_output(task: dict) -> dict:
    """Independent controller-side references; do not call worker kernels here."""
    capability = task["capability"]
    payload = task["payload"]

    if capability == "compute.fp4_vector":
        length = _integer(payload, "length", 1, 1_048_576)
        seed = _seed(payload)
        operation = payload.get("operation")
        if operation not in ("add", "xor"):
            raise ValueError("FP4 operation must be add or xor")
        values = []
        carry_count = 0
        for index in range(length):
            left = (17 * index + 3 * seed + (index >> 4)) % 16
            right = (29 * index + 7 * seed + (index >> 3)) % 16
            if operation == "add":
                carry_count += int(left + right >= 16)
                values.append((left + right) % 16)
            else:
                values.append(left ^ right)
        packed = bytes(
            (values[index] << 4) | (
                values[index + 1] if index + 1 < length else 0
            )
            for index in range(0, length, 2)
        )
        return {
            "operation": operation,
            "cells": length,
            "sha256": hashlib.sha256(packed).hexdigest(),
            "sum": sum(values),
            "carry_count": carry_count,
            "packed_bytes": len(packed),
        }

    if capability == "compute.fp8_vector":
        length = _integer(payload, "length", 1, 1_048_576)
        seed = _seed(payload)
        operation = payload.get("operation")
        if operation not in ("add", "xor"):
            raise ValueError("FP8 operation must be add or xor")
        raw = bytearray()
        total = carry_count = 0
        for index in range(length):
            left = (17 * index + 3 * seed + (index >> 4)) % 16
            right = (29 * index + 7 * seed + (index >> 3)) % 16
            if operation == "add":
                value = left + right
                carry_count += int(value > 15)
            else:
                value = left ^ right
            raw.append(value)
            total += value
        return {
            "operation": operation,
            "cells": length,
            "sha256": hashlib.sha256(raw).hexdigest(),
            "sum": total,
            "carry_count": carry_count,
            "packed_bytes": len(raw),
        }

    if capability == "compute.int32_gemm":
        return _gemm_reference(_integer(payload, "size", 8, 192), _seed(payload))

    if capability == "compute.mandelbrot_tile":
        image_width = _integer(payload, "image_width", 1, 2048)
        image_height = _integer(payload, "image_height", 1, 2048)
        x0 = _integer(payload, "x0", 0, image_width - 1)
        y0 = _integer(payload, "y0", 0, image_height - 1)
        width = _integer(payload, "width", 1, 2048)
        height = _integer(payload, "height", 1, 2048)
        max_iter = _integer(payload, "max_iter", 1, 512)
        if x0 + width > image_width or y0 + height > image_height:
            raise ValueError("Mandelbrot tile exceeds image boundaries")
        if width * height > 65536:
            raise ValueError("Mandelbrot tile exceeds 65536 pixels")
        reference_pixels = bytearray()
        for row in range(y0, y0 + height):
            imaginary = (row / image_height) * 2.0 - 1.0
            for column in range(x0, x0 + width):
                real = (column / image_width) * 3.5 - 2.5
                zr = 0.0
                zi = 0.0
                iteration = 0
                while (zr * zr + zi * zi) <= 4.0 and iteration < max_iter:
                    old_real = zr
                    old_imaginary = zi
                    zr = old_real * old_real - old_imaginary * old_imaginary + real
                    zi = 2.0 * old_real * old_imaginary + imaginary
                    iteration += 1
                reference_pixels.append(iteration & 255)
        raw = bytes(reference_pixels)
        return {
            "tile": [x0, y0, width, height],
            "pixels": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest(),
            "sum": sum(raw),
            "maximum": max(raw, default=0),
        }


    if capability == "image.fractal_tile":
        image_width = _integer(payload, "image_width", 1, 2048)
        image_height = _integer(payload, "image_height", 1, 2048)
        x0 = _integer(payload, "x0", 0, image_width - 1)
        y0 = _integer(payload, "y0", 0, image_height - 1)
        width = _integer(payload, "width", 1, 128)
        height = _integer(payload, "height", 1, 128)
        max_iter = _integer(payload, "max_iter", 1, 255)
        if x0 + width > image_width or y0 + height > image_height:
            raise ValueError("fractal tile exceeds image boundaries")
        # Deliberately independent pixel loop for controller-side verification.
        pixels = bytearray()
        for row in range(y0, y0 + height):
            ci = (row / image_height) * 2.0 - 1.0
            for column in range(x0, x0 + width):
                cr = (column / image_width) * 3.5 - 2.5
                zr = zi = 0.0
                iteration = 0
                while zr * zr + zi * zi <= 4.0 and iteration < max_iter:
                    old_r, old_i = zr, zi
                    zr = old_r * old_r - old_i * old_i + cr
                    zi = 2.0 * old_r * old_i + ci
                    iteration += 1
                pixels.append(iteration & 255)
        raw = bytes(pixels)
        return {
            "tile": [x0, y0, width, height],
            "max_iter": max_iter,
            "pixel_count": len(raw),
            "pixel_sha256": hashlib.sha256(raw).hexdigest(),
            "pixels_b64": base64.b64encode(raw).decode("ascii"),
        }

    if capability == "compute.sha256":
        size_mib = _integer(payload, "size_mib", 1, 64)
        seed = _seed(payload)
        size_bytes = size_mib * 1024 * 1024
        raw = bytes((index * 37 + seed * 13 + 11) & 255
                    for index in range(size_bytes))
        return {
            "size_bytes": size_bytes,
            "sha256": hashlib.sha256(raw).hexdigest(),
            "block_bytes": 65536,
        }

    if capability == "compute.memory_scan":
        size_mib = _integer(payload, "size_mib", 1, 64)
        passes = _integer(payload, "passes", 1, 8)
        seed = _seed(payload)
        size_bytes = size_mib * 1024 * 1024
        pattern = bytes((index * 19 + seed * 23 + 7) & 255
                        for index in range(65536))
        raw = (pattern * ((size_bytes + len(pattern) - 1) // len(pattern)))[:size_bytes]
        one_pass = sum(raw[::64])
        checksum = (one_pass * passes) & 0xFFFFFFFFFFFFFFFF
        return {
            "size_bytes": size_bytes,
            "passes": passes,
            "bytes_scanned": size_bytes * passes,
            "sample_stride_bytes": 64,
            "checksum": checksum,
            "sha256": hashlib.sha256(raw).hexdigest(),
        }

    if capability == "compute.prime_sieve":
        limit = _integer(payload, "limit", 100, 5_000_000)
        flags = bytearray(b"\x01") * (limit + 1)
        flags[0] = 0
        flags[1] = 0
        for prime in range(2, math.isqrt(limit) + 1):
            if flags[prime]:
                for composite in range(prime * prime, limit + 1, prime):
                    flags[composite] = 0
        digest = hashlib.sha256()
        count = total = largest = 0
        for value, flag in enumerate(flags):
            if flag:
                digest.update(struct.pack("<I", value))
                count += 1
                total += value
                largest = value
        return {
            "limit": limit,
            "prime_count": count,
            "sum": total,
            "largest": largest,
            "sha256": digest.hexdigest(),
        }

    if capability == "compute.sort":
        count = _integer(payload, "count", 1, 500_000)
        seed = _seed(payload)
        state = (seed ^ 0xA5A5A5A5) & 0xFFFFFFFF
        values = []
        for _ in range(count):
            state = (1664525 * state + 1013904223) & 0xFFFFFFFF
            values.append(state)
        # Independent four-pass least-significant-byte radix sort. The worker
        # uses Python's built-in comparison sort.
        for shift in (0, 8, 16, 24):
            frequencies = [0] * 256
            for value in values:
                frequencies[(value >> shift) & 255] += 1
            offsets = [0] * 256
            running = 0
            for bucket, frequency in enumerate(frequencies):
                offsets[bucket] = running
                running += frequency
            output = [0] * count
            for value in values:
                bucket = (value >> shift) & 255
                output[offsets[bucket]] = value
                offsets[bucket] += 1
            values = output
        digest = hashlib.sha256()
        checksum = 0
        for offset in range(0, count, 16384):
            block_values = values[offset:offset + 16384]
            digest.update(b"".join(struct.pack("<I", value) for value in block_values))
            checksum += sum(block_values)
        return {
            "count": count,
            "sha256": digest.hexdigest(),
            "sum": checksum,
            "minimum": values[0],
            "maximum": values[-1],
        }

    if capability == "compute.monte_carlo":
        samples = _integer(payload, "samples", 1, 5_000_000)
        state = (_seed(payload) ^ 0x9E3779B9) & 0xFFFFFFFF
        inside = 0
        mask = 0xFFFFFFFF
        for _ in range(samples):
            state = (state ^ ((state << 13) & mask)) & mask
            state ^= state >> 17
            state = (state ^ ((state << 5) & mask)) & mask
            x = (state & 0xFFFFFF) / 16777216.0
            state = (state ^ ((state << 13) & mask)) & mask
            state ^= state >> 17
            state = (state ^ ((state << 5) & mask)) & mask
            y = (state & 0xFFFFFF) / 16777216.0
            if x * x + y * y <= 1.0:
                inside += 1
        return {
            "samples": samples,
            "inside": inside,
            "pi_estimate": 4.0 * inside / samples,
        }

    if capability == "compute.truth_table":
        function_id = _integer(payload, "function_id", 0, 15)
        repeats = _integer(payload, "repeats", 1, 1_000_000)
        digest = hashlib.sha256()
        zero_count = one_count = 0
        for repeat in range(repeats):
            bit_a = repeat & 3
            bit_b = (repeat >> 2) & 3
            row = bytearray()
            for left in range(16):
                for right in range(16):
                    input_index = (((left >> bit_a) & 1) << 1) | ((right >> bit_b) & 1)
                    value = (function_id >> input_index) & 1
                    row.append(value)
                    if value:
                        one_count += 1
                    else:
                        zero_count += 1
            digest.update(row)
        return {
            "function_id": function_id,
            "evaluations": repeats * 256,
            "zero_count": zero_count,
            "one_count": one_count,
            "sha256": digest.hexdigest(),
        }


    if capability == "compute.cache_layout":
        size_bytes = _integer(payload, "size_bytes", 4096, 4 * 1024 * 1024)
        passes = _integer(payload, "passes", 1, 3)
        seed = _seed(payload)
        traversal = payload.get("traversal")
        if traversal not in ("linear", "tiled", "line_interleaved"):
            raise ValueError("traversal must be linear, tiled or line_interleaved")
        raw = bytes((index * 37 + seed * 13 + 11) & 255
                    for index in range(size_bytes))
        if traversal == "linear":
            ordered = raw
        elif traversal == "tiled":
            ordered = b"".join(
                raw[offset:offset + 4096]
                for offset in range(0, size_bytes, 4096)
            )
        else:
            ordered = bytes(
                raw[index]
                for lane in range(64)
                for index in range(lane, size_bytes, 64)
            )
        return {
            "working_set_bytes": size_bytes,
            "passes": passes,
            "traversal": traversal,
            "bytes_touched": size_bytes * passes,
            "checksum": sum(ordered) * passes,
            "traversal_sha256": hashlib.sha256(ordered * passes).hexdigest(),
            "buffer_sha256": hashlib.sha256(raw).hexdigest(),
        }

    if capability == "compute.cellular_lattice":
        width = _integer(payload, "width", 8, 128)
        height = _integer(payload, "height", 8, 128)
        generations = _integer(payload, "generations", 1, 64)
        seed = _seed(payload)
        board = [
            [1 if ((x * 13 + y * 7 + seed * 3) % 11) < 5 else 0
             for x in range(width)]
            for y in range(height)
        ]
        for _ in range(generations):
            evolved = [[0] * width for _ in range(height)]
            for y in range(height):
                for x in range(width):
                    neighbours = sum(
                        board[ny][nx]
                        for ny in range(max(0, y - 1), min(height, y + 2))
                        for nx in range(max(0, x - 1), min(width, x + 2))
                        if nx != x or ny != y
                    )
                    evolved[y][x] = int(
                        neighbours == 3 or (board[y][x] and neighbours == 2)
                    )
            board = evolved
        raw = bytes(cell for row in board for cell in row)
        return {
            "width": width,
            "height": height,
            "generations": generations,
            "alive_cells": sum(raw),
            "sha256": hashlib.sha256(raw).hexdigest(),
            "boundary": "dead",
        }

    raise PermissionError("no independent reference registered for capability")

def build_compute_suite() -> list[dict[str, Any]]:
    """Return the fixed, bounded compute campaign (no arbitrary commands)."""
    tasks: list[dict[str, Any]] = []

    def add(task_id: str, capability: str, payload: dict) -> None:
        tasks.append({
            "task_id": task_id, "capability": capability, "payload": payload,
            "max_attempts": 3,
        })

    for index, length in enumerate((65536, 262144, 1048576)):
        add(f"campaign-fp4-add-{length}", "compute.fp4_vector",
            {"length": length, "seed": 17 + index, "operation": "add"})
        add(f"campaign-fp4-xor-{length}", "compute.fp4_vector",
            {"length": length, "seed": 31 + index, "operation": "xor"})

    add("campaign-fp8-add-1048576", "compute.fp8_vector",
        {"length": 1_048_576, "seed": 73, "operation": "add"})

    for size in (48, 96, 160, 192):
        add(f"campaign-gemm-int32-{size}", "compute.int32_gemm",
            {"size": size, "seed": size * 3 + 1})

    width, image_height, tile_height = 320, 192, 16
    for y0 in range(0, image_height, tile_height):
        add(f"campaign-mandelbrot-y{y0}", "compute.mandelbrot_tile", {
            "x0": 0, "y0": y0, "width": width, "height": tile_height,
            "image_width": width, "image_height": image_height, "max_iter": 128,
        })

    for size_mib in (1, 16, 64):
        add(f"campaign-sha256-{size_mib}m", "compute.sha256",
            {"size_mib": size_mib, "seed": 101 + size_mib})

    for size_mib in (8, 32, 64):
        add(f"campaign-memory-{size_mib}m", "compute.memory_scan",
            {"size_mib": size_mib, "passes": 3, "seed": 211 + size_mib})

    for limit in (1_000_000, 3_000_000, 5_000_000):
        add(f"campaign-primes-{limit}", "compute.prime_sieve", {"limit": limit})

    for count in (100_000, 250_000, 500_000):
        add(f"campaign-sort-{count}", "compute.sort",
            {"count": count, "seed": 307 + count})

    for samples in (500_000, 2_000_000, 5_000_000):
        add(f"campaign-monte-carlo-{samples}", "compute.monte_carlo",
            {"samples": samples, "seed": 401 + samples})

    for function_id in range(16):
        add(f"campaign-truth-table-{function_id}", "compute.truth_table",
            {"function_id": function_id, "repeats": 128})

    # Working sets span small-cache, medium-cache and larger-cache/RAM territory.
    # These are requested sizes, not claims about the guest's physical cache.
    for size_bytes in (65536, 524288, 4194304):
        for traversal in ("linear", "tiled", "line_interleaved"):
            add(f"campaign-cache-{size_bytes}-{traversal}", "compute.cache_layout", {
                "size_bytes": size_bytes, "passes": 1, "seed": 613,
                "traversal": traversal,
            })

    for width, generations in ((32, 24), (64, 32)):
        add(f"campaign-lattice-life-{width}", "compute.cellular_lattice", {
            "width": width, "height": width, "generations": generations,
            "seed": 719,
        })

    return tasks


def percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, math.ceil(fraction * len(ordered)) - 1))
    return round(ordered[index], 6)

#!/usr/bin/env python3
"""Integer-to-integer reversible 5/3 lifting transform for 2D image tiles."""
from __future__ import annotations
import numpy as np


def forward53_1d(values: np.ndarray) -> np.ndarray:
    source = np.asarray(values, dtype=np.int64)
    if source.ndim != 1 or source.size < 2 or source.size % 2:
        raise ValueError("5/3 lifting requires an even one-dimensional vector of length >= 2")
    even, odd = source[::2], source[1::2]
    even_next = np.concatenate((even[1:], even[-1:]))
    detail = odd - np.floor_divide(even + even_next, 2)
    detail_prev = np.concatenate((detail[:1], detail[:-1]))
    smooth = even + np.floor_divide(detail_prev + detail + 2, 4)
    return np.concatenate((smooth, detail)).astype(np.int32)


def inverse53_1d(coefficients: np.ndarray) -> np.ndarray:
    values = np.asarray(coefficients, dtype=np.int64)
    if values.ndim != 1 or values.size < 2 or values.size % 2:
        raise ValueError("inverse 5/3 lifting requires an even vector of length >= 2")
    half = values.size // 2
    smooth, detail = values[:half], values[half:]
    detail_prev = np.concatenate((detail[:1], detail[:-1]))
    even = smooth - np.floor_divide(detail_prev + detail + 2, 4)
    even_next = np.concatenate((even[1:], even[-1:]))
    odd = detail + np.floor_divide(even + even_next, 2)
    restored = np.empty(values.size, dtype=np.int64)
    restored[::2], restored[1::2] = even, odd
    return restored.astype(np.int32)


def forward53_2d(values: np.ndarray, levels: int) -> np.ndarray:
    source = np.asarray(values, dtype=np.int32)
    if source.ndim != 2 or levels < 1:
        raise ValueError("2D transform requires a matrix and at least one level")
    height, width = source.shape
    if height % (2 ** levels) or width % (2 ** levels):
        raise ValueError("dimensions must be divisible by 2**levels")
    output = source.copy()
    active_h, active_w = height, width
    for _ in range(levels):
        rows = np.empty((active_h, active_w), dtype=np.int32)
        for y in range(active_h):
            rows[y, :] = forward53_1d(output[y, :active_w])
        transformed = np.empty_like(rows)
        for x in range(active_w):
            transformed[:, x] = forward53_1d(rows[:, x])
        output[:active_h, :active_w] = transformed
        active_h //= 2
        active_w //= 2
    return output


def inverse53_2d(coefficients: np.ndarray, levels: int) -> np.ndarray:
    source = np.asarray(coefficients, dtype=np.int32)
    if source.ndim != 2 or levels < 1:
        raise ValueError("inverse 2D transform requires a matrix and at least one level")
    height, width = source.shape
    if height % (2 ** levels) or width % (2 ** levels):
        raise ValueError("dimensions must be divisible by 2**levels")
    output = source.copy()
    active_h = height // (2 ** (levels - 1))
    active_w = width // (2 ** (levels - 1))
    for _ in range(levels):
        region = output[:active_h, :active_w]
        columns = np.empty_like(region)
        for x in range(active_w):
            columns[:, x] = inverse53_1d(region[:, x])
        restored = np.empty_like(columns)
        for y in range(active_h):
            restored[y, :] = inverse53_1d(columns[y, :])
        output[:active_h, :active_w] = restored
        active_h *= 2
        active_w *= 2
    return output


def zigzag_varint_encode(values: np.ndarray) -> bytes:
    output = bytearray()
    for item in np.asarray(values, dtype=np.int32).reshape(-1):
        value = int(item)
        encoded = (value << 1) ^ (value >> 31)
        while encoded >= 0x80:
            output.append((encoded & 0x7F) | 0x80)
            encoded >>= 7
        output.append(encoded)
    return bytes(output)


def zigzag_varint_decode(payload: bytes, count: int) -> np.ndarray:
    values = np.empty(count, dtype=np.int32)
    cursor = 0
    for index in range(count):
        encoded, shift = 0, 0
        while True:
            if cursor >= len(payload) or shift > 28:
                raise ValueError("truncated or oversized zigzag varint stream")
            byte = payload[cursor]
            cursor += 1
            encoded |= (byte & 0x7F) << shift
            if byte < 0x80:
                break
            shift += 7
        values[index] = (encoded >> 1) ^ -(encoded & 1)
    if cursor != len(payload):
        raise ValueError("trailing bytes in zigzag varint stream")
    return values

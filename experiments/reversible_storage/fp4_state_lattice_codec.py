#!/usr/bin/env python3
"""Reversible MatrixFlow 4-bit-symbol lattice transform for byte-valued images.

This is the 0..15 state-alphabet lattice, not IEEE FP4 floating-point math.
Each source byte is represented as low/high 4-bit symbols, transformed through
one or more lattice axes, and packed back to two symbols per byte.
"""
from __future__ import annotations
import numpy as np

def _validate_symbols(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values)
    if array.ndim < 1 or array.dtype.kind not in "ui":
        raise ValueError("symbols must be a non-scalar unsigned/integer array")
    if array.size and (int(array.min()) < 0 or int(array.max()) > 15):
        raise ValueError("every symbol must be in the range 0..15")
    return array.astype(np.uint8, copy=False)

def _coupling(values: np.ndarray) -> np.ndarray:
    return ((values.astype(np.uint16) * 5 + 3) & 0x0F).astype(np.uint8)

def transform_axis(values: np.ndarray, axis: int) -> np.ndarray:
    """Apply y[i] = x[i] XOR ((5*x[i-1]+3) mod 16) using original predecessors."""
    source = _validate_symbols(values)
    axis %= source.ndim
    output = source.copy()
    if output.shape[axis] < 2:
        return output
    current = [slice(None)] * output.ndim
    previous = [slice(None)] * output.ndim
    current[axis] = slice(1, None)
    previous[axis] = slice(None, -1)
    # RHS is evaluated before assignment; every predecessor remains the input state.
    output[tuple(current)] = np.bitwise_xor(
        output[tuple(current)], _coupling(output[tuple(previous)])
    )
    return output

def inverse_axis(values: np.ndarray, axis: int) -> np.ndarray:
    """Invert one shear in ascending order so each predecessor is already restored."""
    source = _validate_symbols(values)
    axis %= source.ndim
    output = source.copy()
    for index in range(1, output.shape[axis]):
        current = [slice(None)] * output.ndim
        previous = [slice(None)] * output.ndim
        current[axis] = index
        previous[axis] = index - 1
        output[tuple(current)] ^= _coupling(output[tuple(previous)])
    return output

def transform_lattice(values: np.ndarray, axes: tuple[int, ...]) -> np.ndarray:
    source = _validate_symbols(values)
    normalized = tuple(axis % source.ndim for axis in axes)
    if len(set(normalized)) != len(normalized):
        raise ValueError("lattice axes must be unique")
    output = source.copy()
    for axis in normalized:
        output = transform_axis(output, axis)
    return output

def inverse_lattice(values: np.ndarray, axes: tuple[int, ...]) -> np.ndarray:
    source = _validate_symbols(values)
    normalized = tuple(axis % source.ndim for axis in axes)
    if len(set(normalized)) != len(normalized):
        raise ValueError("lattice axes must be unique")
    output = source.copy()
    for axis in reversed(normalized):
        output = inverse_axis(output, axis)
    return output

def pack_nibbles(values: np.ndarray) -> bytes:
    symbols = _validate_symbols(values).reshape(-1)
    if symbols.size % 2:
        symbols = np.concatenate((symbols, np.zeros(1, dtype=np.uint8)))
    packed = symbols[0::2] | (symbols[1::2] << 4)
    return packed.tobytes()

def unpack_nibbles(payload: bytes, shape: tuple[int, ...]) -> np.ndarray:
    count = int(np.prod(shape))
    raw = np.frombuffer(payload, dtype=np.uint8)
    if raw.size * 2 < count or raw.size * 2 - count > 1:
        raise ValueError("packed symbol length does not match requested shape")
    symbols = np.empty(raw.size * 2, dtype=np.uint8)
    symbols[0::2] = raw & 0x0F
    symbols[1::2] = raw >> 4
    return symbols[:count].reshape(shape)

def encode_image(pixels: np.ndarray, axes: tuple[int, ...]) -> bytes:
    source = np.asarray(pixels)
    if source.ndim != 2 or source.dtype != np.uint8:
        raise ValueError("source image must be a 2D uint8 array")
    symbols = np.stack((source & 0x0F, source >> 4), axis=2)
    if axes:
        symbols = transform_lattice(symbols, axes)
    return pack_nibbles(symbols)

def decode_image(payload: bytes, shape: tuple[int, int], axes: tuple[int, ...]) -> np.ndarray:
    symbols = unpack_nibbles(payload, (shape[0], shape[1], 2))
    if axes:
        symbols = inverse_lattice(symbols, axes)
    return (symbols[:, :, 0] | (symbols[:, :, 1] << 4)).astype(np.uint8)

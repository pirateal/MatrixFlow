#!/usr/bin/env python3
"""Exactness tests for MatrixFlow's reversible 4-bit-symbol lattice image codec."""
from __future__ import annotations
import numpy as np
from fp4_state_lattice_codec import (
    transform_axis, inverse_axis, transform_lattice, inverse_lattice,
    pack_nibbles, unpack_nibbles, encode_image, decode_image,
)

def main() -> None:
    rng = np.random.default_rng(53053)
    for shape in ((1,), (2,), (32,), (8, 8), (16, 16, 2), (64, 64, 2)):
        source = rng.integers(0, 16, size=shape, dtype=np.uint8)
        axes = tuple(range(len(shape)))
        transformed = transform_lattice(source, axes)
        restored = inverse_lattice(transformed, axes)
        assert np.array_equal(restored, source), shape
        packed = pack_nibbles(transformed)
        unpacked = unpack_nibbles(packed, shape)
        assert np.array_equal(unpacked, transformed), shape
    for shape in ((32, 32), (64, 128), (128, 128)):
        pixels = rng.integers(0, 256, size=shape, dtype=np.uint8)
        for axes in ((), (0, 1), (1, 0), (0, 1, 2), (2, 1, 0)):
            encoded = encode_image(pixels, axes)
            restored = decode_image(encoded, shape, axes)
            if not axes:
                assert encoded == pixels.tobytes()
            else:
                assert len(encoded) == pixels.size
            assert np.array_equal(restored, pixels)
    # Exhaustive single-axis bijection on all 256 possible 4-bit pairs.
    pair = (np.arange(256, dtype=np.uint16).reshape(16, 16) & 0x0F).astype(np.uint8)
    encoded = transform_axis(pair, 0)
    decoded = inverse_axis(encoded, 0)
    assert np.array_equal(decoded, pair)
    print("PASS: 4-bit lattice transforms, nibble packing and image encode/decode are exact")

if __name__ == "__main__":
    main()

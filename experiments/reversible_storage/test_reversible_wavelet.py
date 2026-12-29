#!/usr/bin/env python3
"""Exact round-trip tests for the reversible integer 5/3 transform and coefficient codecs."""
from __future__ import annotations
import numpy as np
from reversible_wavelet import (
    forward53_1d, inverse53_1d, forward53_2d, inverse53_2d,
    zigzag_varint_encode, zigzag_varint_decode,
)

def main() -> None:
    rng = np.random.default_rng(53053)
    for length in (2, 4, 16, 32, 128):
        source = rng.integers(-255, 256, size=length, dtype=np.int32)
        assert np.array_equal(inverse53_1d(forward53_1d(source)), source)
    for size in (16, 32, 64, 128):
        source = rng.integers(0, 256, size=(size, size), dtype=np.int32)
        for levels in range(1, min(4, size.bit_length() - 1) + 1):
            transformed = forward53_2d(source, levels)
            assert np.array_equal(inverse53_2d(transformed, levels), source)
            coded = zigzag_varint_encode(transformed)
            decoded = zigzag_varint_decode(coded, transformed.size).reshape(transformed.shape)
            assert np.array_equal(decoded, transformed)
    print("PASS: 1D/2D 5/3 inverse and signed varint coefficient round trips are exact")

if __name__ == "__main__":
    main()

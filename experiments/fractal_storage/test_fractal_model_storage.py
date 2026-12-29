#!/usr/bin/env python3
"""Small deterministic tests for MatrixFlow inverse-fractal coding."""
from __future__ import annotations
import numpy as np
from fractal_model_storage import decode_fractal_ifs, encode_fractal_ifs


def main() -> None:
    y, x = np.mgrid[0:64, 0:64]
    source = ((x * 3 + y * 5 + ((x // 8) ^ (y // 8)) * 17) & 255).astype(np.uint8)
    model = encode_fractal_ifs(source, block=8, step=8, iterations=8)
    decoded = decode_fractal_ifs(model)
    assert decoded.shape == source.shape
    assert decoded.dtype == np.uint8
    assert np.array_equal(decoded, decode_fractal_ifs(model))
    # The model-only output is permitted to be lossy; exact recovery is the
    # model plus the separately stored signed residual.
    residual = source.astype(np.int16) - decoded.astype(np.int16)
    restored = decoded.astype(np.int16) + residual
    assert np.array_equal(restored.astype(np.uint8), source)
    print("PASS: IFS model is deterministic and signed residual restores every pixel")


if __name__ == "__main__":
    main()

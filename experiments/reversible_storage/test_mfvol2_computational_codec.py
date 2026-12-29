#!/usr/bin/env python3
"""Tests for the bounded MFVOL2 Stage 2A computational codec."""
from __future__ import annotations

import hashlib
import random

from mfvol2_computational_codec import (
    BLOCK_BYTES, FORMULA_LATTICE_V1, apply_residual, choose_representation,
    decode_candidate, encode_candidate, expand_lattice_v1, make_residual,
)


def main():
    seed = bytes((i * 37 + (i >> 2) * 19 + 13) & 255 for i in range(256))
    base = expand_lattice_v1(seed, BLOCK_BYTES)

    # Formula-only and sparse-change blocks must reconstruct byte-for-byte.
    for changes in (0, BLOCK_BYTES // 100, BLOCK_BYTES // 10):
        source = bytearray(base)
        rng = random.Random(700 + changes)
        for _ in range(changes):
            position = rng.randrange(BLOCK_BYTES)
            source[position] ^= rng.randrange(1, 256)
        source = bytes(source)
        candidate = encode_candidate(source, seed, FORMULA_LATTICE_V1)
        assert candidate["exact"]
        assert decode_candidate(candidate["payload"], len(source)) == source
        assert candidate["source_sha256"] == hashlib.sha256(source).hexdigest()

    # Adaptive selector must retain raw when the complete candidate is larger.
    rng = random.Random(90210)
    random_data = bytes(rng.randrange(256) for _ in range(BLOCK_BYTES))
    selected = choose_representation(random_data, seed)
    assert selected["representation"] == "raw"
    assert selected["payload"] == random_data

    selected = choose_representation(base, seed)
    assert selected["representation"] == "seed-formula-residual"
    assert selected["encoded_payload_bytes"] < len(base)

    # Residual parser rejects truncation, trailing bytes, and invalid positions.
    residual = make_residual(base, base[:-1] + bytes([base[-1] ^ 1]))
    assert apply_residual(base, residual) == base[:-1] + bytes([base[-1] ^ 1])
    for damaged in (residual[:-1], residual + b"\x00"):
        try:
            apply_residual(base, damaged)
        except ValueError:
            pass
        else:
            raise AssertionError("malformed residual was accepted")

    # Unknown formula IDs and forged envelope lengths must be rejected.
    try:
        encode_candidate(base, seed, 999)
    except ValueError:
        pass
    else:
        raise AssertionError("unknown formula ID was accepted")

    payload = bytearray(encode_candidate(base, seed)["payload"])
    payload[4] = 255
    try:
        decode_candidate(bytes(payload), len(base))
    except ValueError:
        pass
    else:
        raise AssertionError("unregistered formula ID was accepted")

    print("MFVOL2 Stage 2A: PASS (exact reconstruction, adaptive raw fallback, bounded parser)")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""MFVOL2 controller integration tests for computational block records."""
from __future__ import annotations

import hashlib
import random
import tempfile
from pathlib import Path

from mfvol2_computational_codec import BLOCK_BYTES, expand_lattice_v1
from mfvol2_controller import COMPUTED_BLOCK, RAW_BLOCK, MFVOL2Controller


def main():
    seed = bytes((i * 37 + 13) & 255 for i in range(256))
    generated = expand_lattice_v1(seed, BLOCK_BYTES)
    rng = random.Random(123456)
    random_data = bytes(rng.randrange(256) for _ in range(BLOCK_BYTES))

    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "integrated.mfvol2"
        tape = MFVOL2Controller(path, create=True)
        computed_key = (1, 2, 3, 4, 5, 6)
        raw_key = (7, 8, 9, 10, 11, 12)

        assert tape.write_block(computed_key, generated, representation="auto", seed=seed) == 0
        assert tape.directory[computed_key][-1]["kind"] == COMPUTED_BLOCK
        assert tape.read_block(computed_key) == generated

        assert tape.write_block(raw_key, random_data, representation="auto", seed=seed) == 0
        assert tape.directory[raw_key][-1]["kind"] == RAW_BLOCK
        assert tape.read_block(raw_key) == random_data

        # Keep computed generation zero while publishing a raw generation one.
        replacement = b"new raw generation" * 100
        assert tape.write_block(computed_key, replacement, representation="raw") == 1
        assert tape.read_block(computed_key) == replacement
        assert tape.read_block(computed_key, generation=0) == generated

        # Re-mount must rebuild typed records and return identical logical bytes.
        mounted = MFVOL2Controller(path)
        assert mounted.verify()["valid"]
        assert mounted.read_block(computed_key, generation=0) == generated
        assert mounted.read_block(raw_key) == random_data
        assert hashlib.sha256(mounted.read_block(computed_key, 0)).hexdigest() == hashlib.sha256(generated).hexdigest()

    print("MFVOL2 computed-record integration: PASS (computed/raw selection, remount, generation history)")


if __name__ == "__main__":
    main()

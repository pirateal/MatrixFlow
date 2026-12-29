#!/usr/bin/env python3
"""Deterministic tests for the MFVOL2 Stage 1 controller."""
from __future__ import annotations

import hashlib
import tempfile
from pathlib import Path

from mfvol2_controller import MFVOL2Controller


def main():
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "bench.mfvol2"
        tape = MFVOL2Controller(path, create=True)
        expected = {}
        for i in range(100):
            coords = (i, i % 7, 0, 0, 0, 0)
            # Deterministic mixed corpus: structured and pseudo-random-looking bytes.
            if i < 20:
                data = bytes([i]) * (256 * 1024)
            elif i < 40:
                data = bytes((j * 13 + i) & 255 for j in range(256 * 1024))
            elif i < 60:
                data = bytes((j // 64 + i) & 255 for j in range(256 * 1024))
            elif i < 80:
                data = hashlib.shake_256(f"mfvol2-{i}".encode()).digest(256 * 1024)
            else:
                data = hashlib.sha256(f"random-control-{i}".encode()).digest() * 8192
            tape.write_block(coords, data)
            expected[coords] = data

        assert tape.verify()["valid"]
        assert len(tape.directory) == 100
        for coords, data in expected.items():
            assert tape.read_block(coords) == data

        # A second generation preserves the first generation for rewind/history.
        key = (0, 0, 0, 0, 0, 0)
        original = tape.read_block(key, generation=0)
        replacement = b"new generation" * 100
        assert tape.write_block(key, replacement) == 1
        assert tape.read_block(key) == replacement
        assert tape.read_block(key, generation=0) == original

        # Deterministic logical navigation.
        order = tape.logical_order()
        tape.rewind()
        assert tape.space_forward() == order[0]
        assert tape.space_forward(3) == order[3]
        assert tape.space_backward(2) == order[1]
        assert tape.seek(key) == key

        # A torn tail is recoverable without changing committed blocks.
        with path.open("ab") as f:
            f.write(b"MFR2\x02")
        state = tape.recover(truncate_incomplete_tail=True)
        assert not state["incomplete_tail"] and not state["errors"]
        assert tape.read_block(key) == replacement

        # A committed payload bit flip must be detected, never silently skipped.
        record = tape.directory[key][-1]
        with path.open("r+b") as f:
            f.seek(record["payload_offset"])
            first = f.read(1)
            f.seek(record["payload_offset"])
            f.write(bytes([first[0] ^ 1]))
        assert not tape.verify()["valid"]

    print("MFVOL2 Stage 1: PASS (100 blocks, generations, navigation, torn-tail recovery, corruption detection)")


if __name__ == "__main__":
    main()

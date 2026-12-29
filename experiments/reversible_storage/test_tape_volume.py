#!/usr/bin/env python3
"""Crash-tail, reverse-read and integrity tests for the tape-volume prototype."""
from __future__ import annotations
import hashlib
import shutil
import tempfile
from pathlib import Path
from tape_volume import RECORD, RECORD_MAGIC, TapeVolume

def main() -> None:
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        path = root / "test.mfv"
        volume = TapeVolume(path, create=True)
        first, second = b"rule descriptor", bytes(range(64))
        volume.append((0, 0, 0, 0, 0, 3), 3, b'{"format":"test"}')
        volume.append((1, 2, 3, 4, 5, 1), 1, first)
        volume.append((1, 2, 3, 4, 5, 2), 2, second)
        state = volume.scan()
        assert state["record_count"] == 3
        reverse = volume.reverse_read()
        assert [item[0]["kind"] for item in reverse] == [2, 1, 3]
        assert reverse[0][1] == second and reverse[1][1] == first

        # Simulate a runner disappearing after a record header and a partial payload.
        torn = root / "torn.mfv"
        shutil.copyfile(path, torn)
        partial_payload = b"unfinished"
        header = RECORD.pack(
            RECORD_MAGIC, 3, 9, 9, 9, 9, 9, 9, 1,
            len(partial_payload) + 20, hashlib.sha256(partial_payload).digest()
        )
        with torn.open("ab") as handle:
            handle.write(header)
            handle.write(partial_payload)
        torn_volume = TapeVolume(torn)
        torn_state = torn_volume.scan()
        assert torn_state["record_count"] == 3 and torn_state["incomplete_tail"]
        repaired = torn_volume.recover(truncate_incomplete_tail=True)
        assert repaired["record_count"] == 3 and not repaired["incomplete_tail"]
        assert len(torn.read_bytes()) == repaired["valid_end"]
        torn_volume.append((9, 9, 9, 9, 9, 9), 9, b"after-recovery")
        assert torn_volume.scan()["record_count"] == 4

        # A committed payload bit flip is detected, not silently returned.
        damaged = root / "damaged.mfv"
        shutil.copyfile(path, damaged)
        damaged_volume = TapeVolume(damaged)
        record = damaged_volume.records[1]
        with damaged.open("r+b") as handle:
            handle.seek(record["payload_offset"])
            original = handle.read(1)
            handle.seek(record["payload_offset"])
            handle.write(bytes([original[0] ^ 0x01]))
        detected = TapeVolume(damaged).scan()
        assert detected["errors"]
        assert "payload digest mismatch" in detected["errors"][0]
    print("PASS: append, multidimensional addressing, reverse read, torn-tail recovery and hash detection")

if __name__ == "__main__":
    main()

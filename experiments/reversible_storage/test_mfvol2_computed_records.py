#!/usr/bin/env python3
"""MFVOL2 controller integration tests for computational block records."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import random
import tempfile
from pathlib import Path

from mfvol2_computational_codec import BLOCK_BYTES, expand_lattice_v1
from mfvol2_controller import COMPUTED_BLOCK, RAW_BLOCK, MFVOL2Controller


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    seed = bytes((i * 37 + 13) & 255 for i in range(256))
    generated = expand_lattice_v1(seed, BLOCK_BYTES)
    rng = random.Random(123456)
    random_data = bytes(rng.randrange(256) for _ in range(BLOCK_BYTES))
    rows = []

    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "integrated.mfvol2"
        tape = MFVOL2Controller(path, create=True)
        computed_key = (1, 2, 3, 4, 5, 6)
        raw_key = (7, 8, 9, 10, 11, 12)

        assert tape.write_block(computed_key, generated, representation="auto", seed=seed) == 0
        computed_record = tape.directory[computed_key][-1]
        assert computed_record["kind"] == COMPUTED_BLOCK
        assert tape.read_block(computed_key) == generated
        rows.append({
            "case": "formula-generated",
            "representation": "computed",
            "logical_bytes": len(generated),
            "physical_payload_bytes": computed_record["payload_len"],
            "source_sha256": digest(generated),
            "reconstructed_sha256": digest(tape.read_block(computed_key)),
        })

        assert tape.write_block(raw_key, random_data, representation="auto", seed=seed) == 0
        raw_record = tape.directory[raw_key][-1]
        assert raw_record["kind"] == RAW_BLOCK
        assert tape.read_block(raw_key) == random_data
        rows.append({
            "case": "deterministic-random",
            "representation": "raw",
            "logical_bytes": len(random_data),
            "physical_payload_bytes": raw_record["payload_len"],
            "source_sha256": digest(random_data),
            "reconstructed_sha256": digest(tape.read_block(raw_key)),
        })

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
        assert digest(mounted.read_block(computed_key, 0)) == digest(generated)

    report = {
        "schema_version": 1,
        "architecture": platform.machine(),
        "block_bytes": BLOCK_BYTES,
        "rows": rows,
        "generation_history_exact": True,
        "remount_verify": True,
    }
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("MFVOL2 computed-record integration: PASS (computed/raw selection, remount, generation history)")
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()

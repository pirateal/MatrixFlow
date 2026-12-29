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
from mfvol2_controller import (
    COMPUTED_BLOCK, RAW_BLOCK, HEADER, RECORD, TRAILER, MFVOL2Controller,
)


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def row_for(tape, key, source, case):
    record = tape.directory[key][-1]
    reconstructed = tape.read_block(key)
    assert reconstructed == source
    framing = RECORD.size + TRAILER.size
    return {
        "case": case,
        "representation": "computed" if record["kind"] == COMPUTED_BLOCK else "raw",
        "logical_bytes": len(source),
        "payload_bytes": record["payload_len"],
        "record_framing_bytes": framing,
        "physical_record_bytes": framing + record["payload_len"],
        "source_sha256": digest(source),
        "reconstructed_sha256": digest(reconstructed),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    seed = bytes((i * 37 + 13) & 255 for i in range(256))
    generated = expand_lattice_v1(seed, BLOCK_BYTES)
    sparse = bytearray(generated)
    rng_sparse = random.Random(77123)
    for _ in range(BLOCK_BYTES // 100):
        pos = rng_sparse.randrange(BLOCK_BYTES)
        sparse[pos] ^= rng_sparse.randrange(1, 256)
    sparse = bytes(sparse)
    rng = random.Random(123456)
    random_data = bytes(rng.randrange(256) for _ in range(BLOCK_BYTES))
    rows = []

    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "integrated.mfvol2"
        tape = MFVOL2Controller(path, create=True)
        generated_key = (1, 2, 3, 4, 5, 6)
        sparse_key = (2, 2, 3, 4, 5, 6)
        raw_key = (7, 8, 9, 10, 11, 12)

        assert tape.write_block(generated_key, generated, representation="auto", seed=seed) == 0
        assert tape.directory[generated_key][-1]["kind"] == COMPUTED_BLOCK
        rows.append(row_for(tape, generated_key, generated, "formula-generated"))

        assert tape.write_block(sparse_key, sparse, representation="auto", seed=seed) == 0
        assert tape.directory[sparse_key][-1]["kind"] == COMPUTED_BLOCK
        rows.append(row_for(tape, sparse_key, sparse, "sparse-residual-1-percent"))

        assert tape.write_block(raw_key, random_data, representation="auto", seed=seed) == 0
        assert tape.directory[raw_key][-1]["kind"] == RAW_BLOCK
        rows.append(row_for(tape, raw_key, random_data, "deterministic-random"))

        # Keep computed generation zero while publishing a raw generation one.
        replacement = b"new raw generation" * 100
        assert tape.write_block(generated_key, replacement, representation="raw") == 1
        assert tape.read_block(generated_key) == replacement
        assert tape.read_block(generated_key, generation=0) == generated

        mounted = MFVOL2Controller(path)
        assert mounted.verify()["valid"]
        assert mounted.read_block(generated_key, generation=0) == generated
        assert mounted.read_block(sparse_key) == sparse
        assert mounted.read_block(raw_key) == random_data
        assert digest(mounted.read_block(generated_key, 0)) == digest(generated)
        volume_bytes = path.stat().st_size

    report = {
        "schema_version": 2,
        "architecture": platform.machine(),
        "block_bytes": BLOCK_BYTES,
        "volume_header_bytes": HEADER.size,
        "rows": rows,
        "total_logical_bytes_in_corpus": sum(row["logical_bytes"] for row in rows),
        "total_physical_record_bytes_for_corpus": sum(row["physical_record_bytes"] for row in rows),
        "volume_bytes_including_second_generation": volume_bytes,
        "generation_history_exact": True,
        "remount_verify": True,
    }
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("MFVOL2 computed-record integration: PASS (formula, sparse residual, raw fallback, generations)")
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()

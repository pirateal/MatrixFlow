#!/usr/bin/env python3
"""Tests for the serialized MFVOL2 adaptive tile record prototype."""
import argparse
import hashlib
import json
import platform
import random
from pathlib import Path

from mfvol2_tiled_record import (
    ENTRY,
    HEADER,
    decode_tiled_record,
    encode_tiled_record,
)


def lattice(seed, n):
    from mfvol2_computational_codec import expand_lattice_v1
    return expand_lattice_v1(seed, n)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    rows = []
    seed = bytes((i * 37 + 13) & 255 for i in range(256))
    generated = lattice(seed, 256 * 1024)
    sparse = bytearray(generated)
    rng = random.Random(77123)
    for _ in range(len(sparse) // 100):
        sparse[rng.randrange(len(sparse))] ^= rng.randrange(1, 256)
    rng = random.Random(123456)
    random_data = bytes(rng.randrange(256) for _ in range(len(generated)))
    sources = (generated, bytes(sparse), random_data)
    mixed = b"".join(sources[i % 3][i * 4096:(i + 1) * 4096] for i in range(64))

    for name, source in (
        ("formula", generated),
        ("sparse", bytes(sparse)),
        ("random", random_data),
        ("mixed", mixed),
    ):
        record = encode_tiled_record(source)
        restored = decode_tiled_record(record)
        assert restored == source, name
        assert hashlib.sha256(restored).digest() == hashlib.sha256(source).digest()
        assert len(record) > HEADER.size + 64 * ENTRY.size + 32
        rows.append({
            "dataset": name,
            "logical_bytes": len(source),
            "record_bytes": len(record),
            "record_sha256": hashlib.sha256(record).hexdigest(),
            "source_sha256": hashlib.sha256(source).hexdigest(),
            "exact": True,
        })
        print(f"PASS {name}: logical={len(source)} record={len(record)} exact=1")

    valid = encode_tiled_record(generated)
    for pos in (0, HEADER.size, HEADER.size + 64 * ENTRY.size):
        damaged = bytearray(valid)
        damaged[pos] ^= 1
        try:
            decode_tiled_record(bytes(damaged))
        except ValueError:
            pass
        else:
            raise AssertionError(f"corruption at {pos} accepted")

    for damaged in (valid[:-1], valid + b"X"):
        try:
            decode_tiled_record(damaged)
        except ValueError:
            pass
        else:
            raise AssertionError("length corruption accepted")

    print("PASS corruption, truncation and trailing-data rejection")
    report = {
        "schema_version": 1,
        "architecture": platform.machine(),
        "rows": rows,
        "malformed_inputs_rejected": True,
    }
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()

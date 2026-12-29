#!/usr/bin/env python3
"""Seed-and-formula expansion experiment for 256 KiB MatrixFlow storage blocks.

This is a controlled experiment, not a general compressor: it measures how much
data can be regenerated from a compact seed plus a fixed deterministic lattice
rule, and how exact sparse corrections change the total description size.
"""
from __future__ import annotations
import argparse, hashlib, json, platform, random, time
from pathlib import Path

BLOCK_BYTES = 256 * 1024
SEED_BYTES = 256
PROGRAM_DESCRIPTOR_BYTES = 32

def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()

def expand(seed: bytes, length: int) -> bytes:
    if len(seed) != SEED_BYTES:
        raise ValueError("seed must contain exactly 256 bytes")
    # Two-dimensional byte lattice. The first row is the seed. Every later
    # byte depends on three already-known positions; all arithmetic is mod 256.
    out = bytearray(length)
    out[:min(SEED_BYTES, length)] = seed[:min(SEED_BYTES, length)]
    for i in range(SEED_BYTES, length):
        x = i % 256
        up = out[i - 256]
        left = out[i - 1] if x else out[i - 256]
        upper_left = out[i - 257] if x else out[i - 256]
        out[i] = (3 * left + 5 * up + 7 * upper_left + 11) & 0xff
    return bytes(out)

def varint(n: int) -> bytes:
    out = bytearray()
    while n >= 128:
        out.append((n & 127) | 128)
        n >>= 7
    out.append(n)
    return bytes(out)

def make_residual(reference: bytes, source: bytes) -> bytes:
    if len(reference) != len(source):
        raise ValueError("length mismatch")
    changes = [(i, a ^ b) for i, (a, b) in enumerate(zip(reference, source)) if a != b]
    out = bytearray(varint(len(changes)))
    previous = -1
    for position, delta in changes:
        out += varint(position - previous)
        out.append(delta)
        previous = position
    return bytes(out)

def apply_residual(reference: bytes, residual: bytes) -> bytes:
    data = bytearray(reference)
    count, offset, position = 0, 0, -1
    shift = 0
    while True:
        byte = residual[offset]; offset += 1
        count |= (byte & 127) << shift
        if byte < 128: break
        shift += 7
    for _ in range(count):
        delta, shift = 0, 0
        while True:
            byte = residual[offset]; offset += 1
            delta |= (byte & 127) << shift
            if byte < 128: break
            shift += 7
        position += delta
        data[position] ^= residual[offset]; offset += 1
    if offset != len(residual):
        raise ValueError("trailing residual bytes")
    return bytes(data)

def make_seed(kind: str) -> bytes:
    if kind == "structured":
        return bytes(((i * 37 + (i >> 2) * 19 + 13) & 255) for i in range(SEED_BYTES))
    rng = random.Random(0x4D465F32)
    return bytes(rng.randrange(256) for _ in range(SEED_BYTES))

def make_source(kind: str, reference: bytes) -> bytes:
    if kind == "formula":
        return reference
    if kind == "sparse-1pct":
        out = bytearray(reference)
        rng = random.Random(101)
        for _ in range(BLOCK_BYTES // 100):
            i = rng.randrange(BLOCK_BYTES)
            out[i] ^= rng.randrange(1, 256)
        return bytes(out)
    if kind == "sparse-10pct":
        out = bytearray(reference)
        rng = random.Random(102)
        for _ in range(BLOCK_BYTES // 10):
            i = rng.randrange(BLOCK_BYTES)
            out[i] ^= rng.randrange(1, 256)
        return bytes(out)
    if kind == "random":
        rng = random.Random(103)
        return bytes(rng.randrange(256) for _ in range(BLOCK_BYTES))
    raise ValueError(kind)

def evaluate(kind: str, source: bytes, seed: bytes) -> dict:
    started = time.perf_counter()
    generated = expand(seed, len(source))
    residual = make_residual(generated, source)
    reconstructed = apply_residual(generated, residual)
    elapsed = time.perf_counter() - started
    if reconstructed != source:
        raise AssertionError(kind + " reconstruction mismatch")
    # The 32-byte program descriptor is a one-time shared cost. The seed and
    # residual are per block. We report both, never silently omit the code cost.
    per_block = len(seed) + len(residual) + 16  # block header
    return {
        "dataset": kind,
        "raw_bytes": len(source),
        "seed_bytes": len(seed),
        "program_descriptor_shared_bytes": PROGRAM_DESCRIPTOR_BYTES,
        "residual_bytes": len(residual),
        "block_header_bytes": 16,
        "per_block_description_bytes": per_block,
        "including_shared_program_bytes": per_block + PROGRAM_DESCRIPTOR_BYTES,
        "expansion_ratio_vs_per_block_description": len(source) / per_block,
        "expansion_ratio_including_shared_program": len(source) / (per_block + PROGRAM_DESCRIPTOR_BYTES),
        "changed_byte_count": sum(a != b for a, b in zip(generated, source)),
        "source_sha256": sha(source),
        "reconstructed_sha256": sha(reconstructed),
        "exact": reconstructed == source,
        "encode_decode_seconds": round(elapsed, 6),
    }

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for seed_kind in ("structured", "random-seed"):
        seed = make_seed(seed_kind)
        reference = expand(seed, BLOCK_BYTES)
        for kind in ("formula", "sparse-1pct", "sparse-10pct", "random"):
            source = make_source(kind, reference)
            row = evaluate(seed_kind + "/" + kind, source, seed)
            rows.append(row)
            print("SEED_LATTICE " + json.dumps(row, sort_keys=True), flush=True)
    report = {
        "schema_version": 1,
        "architecture": platform.machine(),
        "block_bytes": BLOCK_BYTES,
        "seed_bytes": SEED_BYTES,
        "formula": "row-major 2D byte lattice; x[i]=(3*left+5*up+7*upper_left+11) mod 256",
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))

if __name__ == "__main__":
    main()

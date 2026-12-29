#!/usr/bin/env python3
"""MFVOL2 Stage 3 prototype: tile-wise adaptive exact representation selection.

Cross-architecture validation is performed by the storage research workflow.

Each tile independently compares raw bytes against the closed Stage 2A
seed/formula/XOR-residual candidate. Per-tile descriptor bytes are charged
before selection. This is a research benchmark, not yet an MFVOL2 disk format.
"""
from __future__ import annotations
import argparse, hashlib, json, platform, random
from pathlib import Path
from mfvol2_computational_codec import BLOCK_BYTES, expand_lattice_v1, encode_candidate

TILE_BYTES = 4096
TILE_DESCRIPTOR_BYTES = 12

def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()

def corpus(seed: bytes):
    generated = expand_lattice_v1(seed, BLOCK_BYTES)
    sparse = bytearray(generated)
    rng = random.Random(77123)
    for _ in range(BLOCK_BYTES // 100):
        sparse[rng.randrange(BLOCK_BYTES)] ^= rng.randrange(1, 256)
    rng = random.Random(123456)
    random_data = bytes(rng.randrange(256) for _ in range(BLOCK_BYTES))
    # Mixed block contains alternating generated, sparse and random tiles.
    mixed = bytearray()
    for i in range(BLOCK_BYTES // TILE_BYTES):
        mixed.extend((generated, bytes(sparse), random_data)[i % 3][i*TILE_BYTES:(i+1)*TILE_BYTES])
    return {"formula": generated, "sparse-1pct": bytes(sparse),
            "random": random_data, "mixed-tiles": bytes(mixed)}

def encode_tiled(source: bytes):
    if len(source) % TILE_BYTES:
        raise ValueError("prototype requires a whole number of tiles")
    out = bytearray()
    rows = []
    for offset in range(0, len(source), TILE_BYTES):
        tile = source[offset:offset+TILE_BYTES]
        seed = tile[:256]
        candidate = encode_candidate(tile, seed)
        # Descriptor is charged for either choice; raw tile remains fallback.
        raw_cost = len(tile) + TILE_DESCRIPTOR_BYTES
        computed_cost = len(candidate["payload"]) + TILE_DESCRIPTOR_BYTES
        if computed_cost < raw_cost:
            payload = candidate["payload"]
            representation = "computed"
        else:
            payload = tile
            representation = "raw"
        out.extend(payload)
        rows.append({"tile_index": offset // TILE_BYTES,
                     "representation": representation,
                     "logical_bytes": len(tile),
                     "payload_bytes": len(payload),
                     "descriptor_bytes": TILE_DESCRIPTOR_BYTES,
                     "physical_bytes": len(payload) + TILE_DESCRIPTOR_BYTES})
    return bytes(out), rows

def decode_tiled(source: bytes, rows):
    result = bytearray()
    offset = 0
    for row in rows:
        payload = source[offset:offset+row["payload_bytes"]]
        offset += row["payload_bytes"]
        if len(payload) != row["payload_bytes"]:
            raise ValueError("truncated tile payload")
        if row["representation"] == "raw":
            tile = payload
        elif row["representation"] == "computed":
            from mfvol2_computational_codec import decode_candidate
            tile = decode_candidate(payload, row["logical_bytes"])
        else:
            raise ValueError("unknown tile representation")
        if len(tile) != row["logical_bytes"]:
            raise ValueError("tile logical length mismatch")
        result.extend(tile)
    if offset != len(source):
        raise ValueError("trailing tiled payload bytes")
    return bytes(result)

def run():
    seed = bytes((i * 37 + 13) & 255 for i in range(256))
    reports = []
    for name, original in corpus(seed).items():
        encoded, tiles = encode_tiled(original)
        restored = decode_tiled(encoded, tiles)
        assert restored == original
        logical = len(original)
        physical = sum(t["physical_bytes"] for t in tiles)
        reports.append({
            "dataset": name, "logical_bytes": logical,
            "tile_payload_bytes": len(encoded),
            "tile_descriptor_bytes": len(tiles) * TILE_DESCRIPTOR_BYTES,
            "estimated_physical_bytes": physical,
            "raw_baseline_with_same_descriptors": logical + len(tiles) * TILE_DESCRIPTOR_BYTES,
            "ratio_raw_to_tiled": (logical + len(tiles)*TILE_DESCRIPTOR_BYTES) / physical,
            "computed_tiles": sum(t["representation"] == "computed" for t in tiles),
            "raw_tiles": sum(t["representation"] == "raw" for t in tiles),
            "exact": True, "source_sha256": sha(original),
            "reconstructed_sha256": sha(restored),
            "tile_map": tiles,
        })
    return {"schema_version": 1, "architecture": platform.machine(),
            "tile_bytes": TILE_BYTES, "tile_descriptor_bytes": TILE_DESCRIPTOR_BYTES,
            "rows": reports}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = run()
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, sort_keys=True)+"\n", encoding="utf-8")
    print("MFVOL2 adaptive tile prototype: PASS (exact reconstruction)")
    print(json.dumps({k:v for k,v in report.items() if k != "rows"}, sort_keys=True))
    for row in report["rows"]:
        print(json.dumps({k:v for k,v in row.items() if k != "tile_map"}, sort_keys=True))
if __name__ == "__main__":
    main()

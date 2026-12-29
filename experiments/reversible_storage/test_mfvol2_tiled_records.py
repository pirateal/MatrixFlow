#!/usr/bin/env python3
"""Stage 3C: MFVOL2 controller integration for serialized adaptive tile records."""
from __future__ import annotations
import argparse, hashlib, json, platform, random, tempfile
from pathlib import Path
from mfvol2_computational_codec import BLOCK_BYTES, expand_lattice_v1
from mfvol2_controller import HEADER, RECORD, TRAILER, RAW_BLOCK, TILED_BLOCK, MFVOL2Controller

def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    seed = bytes((i * 37 + 13) & 255 for i in range(256))
    generated = expand_lattice_v1(seed, BLOCK_BYTES)
    sparse = bytearray(generated)
    rng = random.Random(77123)
    for _ in range(BLOCK_BYTES // 100):
        sparse[rng.randrange(BLOCK_BYTES)] ^= rng.randrange(1, 256)
    sparse = bytes(sparse)
    rng = random.Random(123456)
    random_data = bytes(rng.randrange(256) for _ in range(BLOCK_BYTES))
    sources = (generated, sparse, random_data)
    mixed = b"".join(sources[i % 3][i * 4096:(i + 1) * 4096] for i in range(64))
    datasets = (("formula", generated), ("sparse", sparse), ("random", random_data), ("mixed", mixed))
    rows = []
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "stage3c.mfvol2"
        tape = MFVOL2Controller(path, create=True)
        keys = {}
        for i, (name, source) in enumerate(datasets):
            key = (i + 1, 2, 3, 4, 5, 6)
            keys[name] = key
            assert tape.write_block(key, source, representation="tiled") == 0
            record = tape.directory[key][-1]
            assert record["kind"] == TILED_BLOCK
            restored = tape.read_block(key)
            assert restored == source
            rows.append({
                "dataset": name, "kind": record["kind"], "logical_bytes": len(source),
                "tiled_payload_bytes": record["payload_len"],
                "outer_header_bytes": RECORD.size, "commit_trailer_bytes": TRAILER.size,
                "physical_record_bytes": RECORD.size + record["payload_len"] + TRAILER.size,
                "source_sha256": sha(source), "reconstructed_sha256": sha(restored), "exact": True,
            })
        replacement = b"replacement generation" * 97
        assert tape.write_block(keys["formula"], replacement, representation="raw") == 1
        assert tape.directory[keys["formula"]][-1]["kind"] == RAW_BLOCK
        assert tape.read_block(keys["formula"]) == replacement
        assert tape.read_block(keys["formula"], generation=0) == generated
        order = tape.logical_order()
        tape.rewind()
        assert tape.space_forward() == order[0]
        assert tape.seek(keys["mixed"]) == keys["mixed"]
        assert tape.space_backward() == keys["sparse"]
        mounted = MFVOL2Controller(path)
        assert mounted.verify()["valid"]
        for name, source in datasets:
            assert mounted.read_block(keys[name], generation=0) == source
        with path.open("ab") as f:
            f.write(b"MFR2\\x02")
        recovered = mounted.recover(truncate_incomplete_tail=True)
        assert not recovered["incomplete_tail"] and not recovered["errors"]
        assert mounted.verify()["valid"]
        volume_bytes = path.stat().st_size
    with tempfile.TemporaryDirectory() as td:
        corrupt_path = Path(td) / "corrupt.mfvol2"
        corrupt = MFVOL2Controller(corrupt_path, create=True)
        corrupt.write_block((9, 8, 7, 6, 5, 4), generated, representation="tiled")
        rec = corrupt.directory[(9, 8, 7, 6, 5, 4)][0]
        with corrupt_path.open("r+b") as f:
            f.seek(rec["payload_offset"] + 40)
            byte = f.read(1)
            f.seek(rec["payload_offset"] + 40)
            f.write(bytes([byte[0] ^ 1]))
        assert not corrupt.verify()["valid"]
    report = {
        "schema_version": 1, "architecture": platform.machine(), "block_bytes": BLOCK_BYTES,
        "volume_header_bytes": HEADER.size, "outer_record_header_bytes": RECORD.size,
        "commit_trailer_bytes": TRAILER.size, "rows": rows,
        "total_logical_bytes": sum(row["logical_bytes"] for row in rows),
        "total_physical_record_bytes": sum(row["physical_record_bytes"] for row in rows),
        "volume_bytes_with_generation_history": volume_bytes, "generation_history_exact": True,
        "navigation_exact": True, "remount_verify": True, "torn_tail_recovery": True,
        "committed_corruption_rejected": True,
    }
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\\n", encoding="utf-8")
    print("MFVOL2 Stage 3C tiled-record integration: PASS")
    print(json.dumps(report, sort_keys=True))

if __name__ == "__main__":
    main()

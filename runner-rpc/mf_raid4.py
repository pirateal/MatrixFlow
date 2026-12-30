#!/usr/bin/env python3
"""Four-node 3+1 XOR stripe store for MatrixFlow model/artifact staging.

This is a deterministic storage-layout prototype. It operates on four local
node roots so the codec and single-node recovery can be tested without a
network. The network transport can place each node root on a separate worker.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import tempfile
import uuid
from typing import Iterable

MAGIC = "matrixflow-raid4-xor-v1"


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def xor_bytes(parts: Iterable[bytes], size: int) -> bytes:
    out = bytearray(size)
    for part in parts:
        for i, value in enumerate(part):
            out[i] ^= value
    return bytes(out)


def encode_file(source: pathlib.Path, roots: list[pathlib.Path], output: pathlib.Path,
                chunk_size: int = 4 * 1024 * 1024) -> dict:
    if len(roots) != 4:
        raise ValueError("exactly four node roots are required")
    if chunk_size < 4096:
        raise ValueError("chunk_size must be at least 4096 bytes")
    size = source.stat().st_size
    stripe_count = (size + (3 * chunk_size) - 1) // (3 * chunk_size)
    object_id = uuid.uuid4().hex
    records = []
    with source.open("rb") as stream:
        for stripe in range(stripe_count):
            data = [stream.read(chunk_size) for _ in range(3)]
            data = [part.ljust(chunk_size, b"\0") for part in data]
            parity = xor_bytes(data, chunk_size)
            parity_node = stripe % 4
            shard_payloads: list[bytes | None] = [None] * 4
            shard_payloads[parity_node] = parity
            data_nodes = [n for n in range(4) if n != parity_node]
            for payload, node in zip(data, data_nodes):
                shard_payloads[node] = payload
            hashes = []
            for node, payload in enumerate(shard_payloads):
                assert payload is not None
                target = roots[node] / "shards" / object_id / f"stripe-{stripe:08d}.bin"
                target.parent.mkdir(parents=True, exist_ok=True)
                fd, temp_name = tempfile.mkstemp(prefix=".shard-", dir=target.parent)
                try:
                    with os.fdopen(fd, "wb") as out_stream:
                        out_stream.write(payload)
                        out_stream.flush()
                        os.fsync(out_stream.fileno())
                    os.replace(temp_name, target)
                finally:
                    if os.path.exists(temp_name):
                        os.unlink(temp_name)
                hashes.append(sha256(payload))
            records.append({"stripe": stripe, "parity_node": parity_node,
                            "data_nodes": data_nodes, "sha256_by_node": hashes})
    manifest = {
        "format": MAGIC,
        "source_name": source.name,
        "object_id": object_id,
        "source_size": size,
        "chunk_size": chunk_size,
        "stripe_data_chunks": 3,
        "node_count": 4,
        "fault_tolerance": "any one node per stripe",
        "usable_capacity_fraction": 0.75,
        "stripes": records,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def restore_file(roots: list[pathlib.Path], manifest_path: pathlib.Path,
                 destination: pathlib.Path, missing_nodes: set[int] | None = None) -> dict:
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("format") != MAGIC or len(roots) != 4:
        raise ValueError("unsupported manifest or node count")
    missing_nodes = set(missing_nodes or ())
    if len(missing_nodes) > 1 or any(n not in range(4) for n in missing_nodes):
        raise ValueError("3+1 XOR layout can recover exactly one missing node")
    destination.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with destination.open("wb") as out_stream:
        for record in manifest["stripes"]:
            stripe = int(record["stripe"])
            shards: list[bytes | None] = []
            for node in range(4):
                path = roots[node] / "shards" / manifest["object_id"] / f"stripe-{stripe:08d}.bin"
                if node in missing_nodes or not path.exists():
                    shards.append(None)
                    continue
                payload = path.read_bytes()
                expected = record["sha256_by_node"][node]
                if sha256(payload) != expected:
                    raise ValueError(f"checksum mismatch: node={node} stripe={stripe}")
                shards.append(payload)
            absent = [n for n, payload in enumerate(shards) if payload is None]
            if len(absent) > 1:
                raise ValueError(f"stripe {stripe} has {len(absent)} missing shards")
            if absent:
                lost = absent[0]
                available = [payload for payload in shards if payload is not None]
                shards[lost] = xor_bytes(available, manifest["chunk_size"])
                if sha256(shards[lost]) != record["sha256_by_node"][lost]:
                    raise ValueError(f"reconstruction checksum mismatch: node={lost} stripe={stripe}")
            parity_node = int(record["parity_node"])
            data_nodes = record["data_nodes"]
            for node in data_nodes:
                payload = shards[int(node)]
                assert payload is not None
                out_stream.write(payload)
                written += len(payload)
    with destination.open("r+b") as stream:
        stream.truncate(int(manifest["source_size"]))
    actual = sha256_file(destination)
    return {"status": "PASS", "bytes": destination.stat().st_size,
            "sha256": actual, "stripes": len(manifest["stripes"]),
            "recovered_nodes": sorted(missing_nodes)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    enc = sub.add_parser("encode")
    enc.add_argument("--input", required=True)
    enc.add_argument("--roots", nargs=4, required=True)
    enc.add_argument("--manifest", required=True)
    enc.add_argument("--chunk-size", type=int, default=4 * 1024 * 1024)
    dec = sub.add_parser("restore")
    dec.add_argument("--roots", nargs=4, required=True)
    dec.add_argument("--manifest", required=True)
    dec.add_argument("--output", required=True)
    dec.add_argument("--missing-node", type=int, action="append", default=[])
    args = parser.parse_args()
    if args.command == "encode":
        result = encode_file(pathlib.Path(args.input), [pathlib.Path(x) for x in args.roots],
                             pathlib.Path(args.manifest), args.chunk_size)
    else:
        result = restore_file([pathlib.Path(x) for x in args.roots],
                              pathlib.Path(args.manifest), pathlib.Path(args.output),
                              set(args.missing_node))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

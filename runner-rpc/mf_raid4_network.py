#!/usr/bin/env python3
"""Networked four-node 3+1 XOR shard placement and recovery."""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import urllib.error
import urllib.request
import uuid


FORMAT = "matrixflow-raid4-http-v1"


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def digest_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def xor_parts(parts, size):
    out = bytearray(size)
    for part in parts:
        for i, value in enumerate(part):
            out[i] ^= value
    return bytes(out)


def request(url: str, token: str, method: str, payload: bytes | None = None):
    headers = {"Authorization": "Bearer " + token}
    if payload is not None:
        headers["Content-Type"] = "application/octet-stream"
        headers["X-Content-SHA256"] = digest(payload)
    req = urllib.request.Request(url, data=payload, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=60) as response:
        body = response.read()
        remote_hash = response.headers.get("X-Content-SHA256")
    if method == "GET" and remote_hash and digest(body) != remote_hash:
        raise ValueError("node returned a shard with an invalid transport checksum")
    return body


def shard_url(base: str, key: str) -> str:
    return base.rstrip("/") + "/v1/shards/" + key


def encode(source: pathlib.Path, nodes: list[str], token: str,
           manifest_path: pathlib.Path, chunk_size: int = 4 * 1024 * 1024):
    if len(nodes) != 4:
        raise ValueError("exactly four storage nodes are required")
    if chunk_size < 4096 or chunk_size > 64 * 1024 * 1024:
        raise ValueError("chunk size must be between 4 KiB and 64 MiB")
    size = source.stat().st_size
    stripe_count = (size + 3 * chunk_size - 1) // (3 * chunk_size)
    object_id = uuid.uuid4().hex
    records = []
    with source.open("rb") as stream:
        for stripe in range(stripe_count):
            data = [stream.read(chunk_size) for _ in range(3)]
            data = [part.ljust(chunk_size, b"\0") for part in data]
            parity = xor_parts(data, chunk_size)
            parity_node = stripe % 4
            by_node = [None] * 4
            by_node[parity_node] = parity
            data_nodes = [n for n in range(4) if n != parity_node]
            for payload, node in zip(data, data_nodes):
                by_node[node] = payload
            hashes = []
            for node, payload in enumerate(by_node):
                key = f"matrixflow/{object_id}/stripe-{stripe:08d}.bin"
                request(shard_url(nodes[node], key), token, "PUT", payload)
                hashes.append(digest(payload))
            records.append({"stripe": stripe, "parity_node": parity_node,
                            "data_nodes": data_nodes, "sha256_by_node": hashes})
    manifest = {
        "format": FORMAT, "source_name": source.name, "object_id": object_id, "source_size": size,
        "chunk_size": chunk_size, "node_count": 4, "data_chunks_per_stripe": 3,
        "usable_capacity_fraction": 0.75, "fault_tolerance": "one node",
        "stripes": records,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def restore(nodes: list[str], token: str, manifest_path: pathlib.Path,
            destination: pathlib.Path, missing_nodes: set[int] | None = None):
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("format") != FORMAT or len(nodes) != 4:
        raise ValueError("unsupported manifest or node count")
    missing_nodes = set(missing_nodes or ())
    if len(missing_nodes) > 1 or any(n not in range(4) for n in missing_nodes):
        raise ValueError("3+1 XOR layout can recover exactly one missing node")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("wb") as output:
        for record in manifest["stripes"]:
            stripe = int(record["stripe"])
            shards = []
            for node in range(4):
                if node in missing_nodes:
                    shards.append(None)
                    continue
                key = f"matrixflow/{manifest['object_id']}/stripe-{stripe:08d}.bin"
                try:
                    payload = request(shard_url(nodes[node], key), token, "GET")
                except (urllib.error.URLError, TimeoutError, OSError):
                    payload = None
                if payload is not None and digest(payload) != record["sha256_by_node"][node]:
                    raise ValueError(f"checksum mismatch node={node} stripe={stripe}")
                shards.append(payload)
            absent = [n for n, payload in enumerate(shards) if payload is None]
            if len(absent) > 1:
                raise ValueError(f"stripe {stripe} has {len(absent)} unavailable shards")
            if absent:
                lost = absent[0]
                shards[lost] = xor_parts([x for x in shards if x is not None],
                                         manifest["chunk_size"])
                if digest(shards[lost]) != record["sha256_by_node"][lost]:
                    raise ValueError(f"recovery checksum mismatch node={lost} stripe={stripe}")
            for node in record["data_nodes"]:
                output.write(shards[int(node)])
    with destination.open("r+b") as stream:
        stream.truncate(int(manifest["source_size"]))
    return {"status": "PASS", "bytes": destination.stat().st_size,
            "sha256": digest_file(destination),
            "stripes": len(manifest["stripes"]),
            "recovered_nodes": sorted(missing_nodes)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    enc = sub.add_parser("encode")
    enc.add_argument("--input", required=True)
    enc.add_argument("--nodes", nargs=4, required=True)
    enc.add_argument("--token-file", required=True)
    enc.add_argument("--manifest", required=True)
    enc.add_argument("--chunk-size", type=int, default=4 * 1024 * 1024)
    dec = sub.add_parser("restore")
    dec.add_argument("--nodes", nargs=4, required=True)
    dec.add_argument("--token-file", required=True)
    dec.add_argument("--manifest", required=True)
    dec.add_argument("--output", required=True)
    dec.add_argument("--missing-node", type=int, action="append", default=[])
    args = parser.parse_args()
    token = pathlib.Path(args.token_file).read_text().strip()
    if len(token) < 32:
        raise SystemExit("token must contain at least 32 characters")
    if args.command == "encode":
        result = encode(pathlib.Path(args.input), args.nodes, token,
                        pathlib.Path(args.manifest), args.chunk_size)
    else:
        result = restore(args.nodes, token, pathlib.Path(args.manifest),
                         pathlib.Path(args.output), set(args.missing_node))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

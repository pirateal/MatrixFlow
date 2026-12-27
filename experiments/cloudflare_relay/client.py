#!/usr/bin/env python3
"""MatrixFlow Cloudflare relay probe. Requires websockets>=14,<15."""
import argparse
import asyncio
import base64
import hashlib
import json
import os
import secrets
import sys
import time
from websockets.asyncio.client import connect

async def main():
    p = argparse.ArgumentParser()
    p.add_argument("--role", choices=("a", "b"), required=True)
    p.add_argument("--relay-url", default=os.environ.get("MF_RELAY_URL"))
    p.add_argument("--token", default=os.environ.get("MF_RELAY_TOKEN"))
    p.add_argument("--payload-mib", type=int, default=1)
    p.add_argument("--timeout", type=float, default=90)
    args = p.parse_args()
    if not args.relay_url or not args.token:
        raise SystemExit("MF_RELAY_URL and MF_RELAY_TOKEN are required")
    if not 1 <= args.payload_mib <= 64:
        raise SystemExit("--payload-mib must be between 1 and 64")
    peer = "runner-" + args.role
    other = "runner-" + ("b" if args.role == "a" else "a")
    url = args.relay_url.rstrip("/") + "/connect?peer=" + peer
    headers = {"Authorization": "Bearer " + args.token}
    payload_size = args.payload_mib * 1024 * 1024

    async with connect(url, additional_headers=headers, open_timeout=20,
                       ping_interval=20, ping_timeout=20, max_size=payload_size + 65536) as ws:
        first = await asyncio.wait_for(ws.recv(), args.timeout)
        if not isinstance(first, str) or json.loads(first).get("type") != "ready":
            raise RuntimeError("Relay did not send ready control message")
        print("RELAY_CONNECTED", peer, flush=True)

        # Wait until the other independent GitHub runner has registered.
        deadline = time.monotonic() + args.timeout
        while time.monotonic() < deadline:
            try:
                msg = await asyncio.wait_for(ws.recv(), min(2, max(.1, deadline-time.monotonic())))
            except asyncio.TimeoutError:
                continue
            if isinstance(msg, str):
                event = json.loads(msg)
                if event.get("type") == "peer_joined" and event.get("peer") == other:
                    break
        else:
            raise TimeoutError("Timed out waiting for the other runner to join")
        print("BOTH_PEERS_REGISTERED", peer, other, flush=True)

        # Each runner sends a different deterministic binary payload to the other.
        raw = bytes(((i * 31 + (0x41 if args.role == "a" else 0x42)) & 255)
                    for i in range(payload_size))
        digest = hashlib.sha256(raw).hexdigest()
        header = {"from": peer, "to": other, "type": "data",
                  "id": secrets.token_hex(8), "bytes": len(raw), "sha256": digest}
        frame = json.dumps(header, separators=(",", ":")).encode() + b"\n" + raw
        started = time.perf_counter()
        await ws.send(frame)
        print("BINARY_FRAME_SENT", peer, len(raw), flush=True)

        while True:
            incoming = await asyncio.wait_for(ws.recv(), args.timeout)
            if isinstance(incoming, str):
                event = json.loads(incoming)
                if event.get("type") == "error":
                    raise RuntimeError("Relay error: " + json.dumps(event))
                continue
            boundary = incoming.find(b"\n")
            if boundary < 1:
                raise RuntimeError("Malformed relayed binary frame")
            meta = json.loads(incoming[:boundary])
            body = incoming[boundary+1:]
            if meta.get("from") != other or meta.get("to") != peer:
                raise RuntimeError("Unexpected peer route")
            actual = hashlib.sha256(body).hexdigest()
            if len(body) != meta.get("bytes") or actual != meta.get("sha256"):
                raise RuntimeError("Payload integrity failure")
            elapsed = time.perf_counter() - started
            print(json.dumps({
                "result": "BIDIRECTIONAL_BINARY_DELIVERY_OK",
                "receiver": peer, "sender": other,
                "payload_bytes": len(body), "sha256": actual,
                "integrity": "verified",
                "elapsed_seconds": round(elapsed, 6),
                "goodput_mbps": round(len(body)*8/elapsed/1_000_000, 3)
            }), flush=True)
            break

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except Exception as exc:
        print("MATRIXFLOW_RELAY_PROBE_FAILED", type(exc).__name__, str(exc), file=sys.stderr)
        raise

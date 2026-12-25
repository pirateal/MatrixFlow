#!/usr/bin/env python3
"""Eight-node all-to-all MatrixFlow MFC1 message exchange."""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from agent import NetworkAgent  # noqa: E402


def payload_for(run_id: str, sender: str, recipient: str) -> bytes:
    seed = f"MFC1-MESH|{run_id}|{sender}|{recipient}".encode("utf-8")
    return hashlib.sha256(seed).digest() * 32


def main() -> int:
    parser = argparse.ArgumentParser(description="Run one worker in an eight-node MFC1 full mesh")
    parser.add_argument("--url", required=True)
    parser.add_argument("--worker-id", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--timeout", type=float, default=180.0)
    args = parser.parse_args()
    if args.workers != 8 or args.worker_id not in {f"worker-{i}" for i in range(8)}:
        parser.error("this experiment requires worker-0 through worker-7")
    token = os.environ.get("MFC_TOKEN", "")
    if token.count(".") != 2:
        parser.error("MFC_TOKEN must contain the GitHub Actions OIDC JWT")

    worker_index = int(args.worker_id.rsplit("-", 1)[1])
    peers = [f"worker-{i}" for i in range(args.workers) if i != worker_index]
    agent = NetworkAgent(args.url, args.worker_id, token, timeout=25.0)
    sent = 0
    received_from: set[str] = set()
    receive_round_trips = 0
    started = time.perf_counter()
    try:
        connected = agent.connect(agent_name=f"MatrixFlow-{args.worker_id}")
        if connected.get("user_id") != args.worker_id or connected.get("protocol") != "MFC1":
            raise RuntimeError(f"unexpected relay identity: {connected}")
        for peer in peers:
            message_id = f"r{args.run_id}-{args.worker_id}-to-{peer}"
            result = agent.send(
                peer, payload_for(args.run_id, args.worker_id, peer),
                "application/octet-stream", message_id=message_id,
            )
            if result.get("queued") is not True:
                raise RuntimeError(f"relay did not queue message for {peer}: {result}")
            sent += 1

        deadline = time.monotonic() + args.timeout
        while len(received_from) < len(peers):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                missing = sorted(set(peers) - received_from)
                raise TimeoutError(f"timed out waiting for peer messages: {missing}")
            incoming = agent.receive(min(10.0, remaining))
            receive_round_trips += 1
            if incoming is None:
                continue
            metadata, payload = incoming
            sender = metadata.get("from")
            expected_message_id = f"r{args.run_id}-{sender}-to-{args.worker_id}"
            if (sender not in peers
                    or metadata.get("to") != args.worker_id
                    or metadata.get("message_id") != expected_message_id
                    or payload != payload_for(args.run_id, sender, args.worker_id)):
                raise RuntimeError(f"invalid or corrupted peer message: {metadata}")
            agent.acknowledge(metadata["message_id"])
            received_from.add(sender)

        total_ms = (time.perf_counter() - started) * 1000
        print(f"MESH_WORKER_ID={args.worker_id}")
        print("MESH_PROTOCOL=MFC1")
        print(f"MESH_MESSAGES_SENT={sent}")
        print(f"MESH_MESSAGES_RECEIVED={len(received_from)}")
        print(f"MESH_RECEIVE_ROUND_TRIPS={receive_round_trips}")
        print("MESH_BIDIRECTIONAL=PASS")
        print(f"MESH_TOTAL_MS={total_ms:.2f}")
        return 0
    finally:
        agent.close()


if __name__ == "__main__":
    raise SystemExit(main())

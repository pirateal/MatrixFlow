#!/usr/bin/env python3
"""Single-tile MFNF coordinator endpoint for a short-lived WSS tunnel."""
from __future__ import annotations

import argparse
import json
import socket
import hmac
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "network_controller"))

from durable_task_queue import DurableTaskQueue
from mfnf_coordinator_session import dispatch_one_queued_tile
from mfnf_durable_task_bridge import enqueue_tile, verify_completed_tile
from mfnf_tile_envelope import TileEnvelope
from mfnf_two_worker_tile import pack_i4
from mfnf_websocket_transport import accept_websocket
from mfnf_worker_session import (
    PROTOCOL_VERSION, registration_proof, recv_record, send_record,
)

WORKER_ID = "gha-wss-worker-1"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", required=True, type=Path)
    parser.add_argument("--bind", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--secret-file", required=True, type=Path)
    args = parser.parse_args()

    secret = bytes.fromhex(args.secret_file.read_text(encoding="utf-8").strip())
    queue = DurableTaskQueue(args.db)
    envelope = TileEnvelope(
        session_id="gha-live-wss",
        task_id="gha-live-wss-tile-0001",
        source_worker="coordinator",
        destination_worker=WORKER_ID,
        sequence=1,
        tensor_id="gha-live-wss-tensor",
        tile_index=(0, 0, 0),
        dtype="int4",
        shape=(2, 2, 2),
        payload=pack_i4((1, 2, 3, 4, 5, 6, 7, 7)),
    )
    enqueue_tile(queue, envelope)

    listener = socket.socket()
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind((args.bind, args.port))
    listener.listen(1)
    stream = None
    try:
        raw, _address = listener.accept()
        # The public WSS TLS session terminates at the tunnel edge; cloudflared
        # forwards the upgraded HTTP connection to this loopback-only listener.
        stream = accept_websocket(raw)
        hello = recv_record(stream)
        worker_id = hello.get("worker_id")
        if (hello.get("kind") != "register"
                or hello.get("version") != PROTOCOL_VERSION
                or worker_id != WORKER_ID):
            raise PermissionError("invalid WSS worker registration")
        expected = registration_proof(secret, worker_id)
        if not hmac.compare_digest(str(hello.get("auth", "")), expected):
            raise PermissionError("WSS worker authentication failed")
        send_record(stream, {
            "kind": "registered",
            "version": PROTOCOL_VERSION,
            "worker_id": worker_id,
        })
        completion = dispatch_one_queued_tile(
            stream, queue, worker_id, lease_seconds=90
        )
        if completion is None:
            raise RuntimeError("no tile was available for the WSS worker")
        verification = verify_completed_tile(
            queue, envelope.task_id, envelope
        )
        if completion["values"] != [19, 20, 43, 46] or not verification["verified"]:
            raise RuntimeError("independent coordinator verification failed")
        print(json.dumps({
            "worker_id": worker_id,
            "task_id": completion["task_id"],
            "values": completion["values"],
            "result_sha256": completion["result_sha256"],
            "committed": completion["completed"],
            "verified": verification["verified"],
            "transport": "live-wss",
        }, sort_keys=True), flush=True)
    finally:
        if stream is not None:
            stream.close()
        listener.close()


if __name__ == "__main__":
    main()

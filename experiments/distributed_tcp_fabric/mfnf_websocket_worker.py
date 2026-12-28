#!/usr/bin/env python3
"""One-task MFNF worker client over an outbound WSS tunnel connection."""
from __future__ import annotations

import argparse
import json
import socket
import ssl
import time
from pathlib import Path

from mfnf_durable_session import compute_task_record
from mfnf_websocket_transport import connect_websocket
from mfnf_worker_session import (
    PROTOCOL_VERSION, recv_record, registration_proof, send_record,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--connection", required=True, type=Path)
    parser.add_argument("--worker-id", default="gha-wss-worker-1")
    args = parser.parse_args()

    connection = json.loads(args.connection.read_text(encoding="utf-8"))
    url = connection["url"]
    from urllib.parse import urlsplit
    print(f"Connecting to WSS host: {urlsplit(url).hostname}", flush=True)
    secret = bytes.fromhex(connection["secret_hex"])
    stream = None
    last_error = None
    for attempt in range(20):
        try:
            stream = connect_websocket(url, timeout=12.0)
            break
        except (OSError, ssl.SSLError, socket.gaierror) as exc:
            last_error = exc
            if attempt == 19:
                raise
            time.sleep(2.0)
    if stream is None:
        raise ConnectionError(f"could not connect to WSS coordinator: {last_error}")
    try:
        send_record(stream, {
            "kind": "register",
            "version": PROTOCOL_VERSION,
            "worker_id": args.worker_id,
            "auth": registration_proof(secret, args.worker_id),
        })
        registration = recv_record(stream)
        if registration.get("kind") != "registered":
            raise RuntimeError("coordinator rejected WSS worker registration")
        task = recv_record(stream)
        result = compute_task_record(task, args.worker_id)
        # Match WorkerSession.return_result()'s nested result envelope exactly.
        send_record(stream, {
            "kind": "result",
            "worker_id": args.worker_id,
            "task_id": result["task_id"],
            "result": {
                "result_b64": result["result_b64"],
                "result_sha256": result["result_sha256"],
            },
        })
        print(json.dumps({
            "worker_id": args.worker_id,
            "task_id": result["task_id"],
            "result_sha256": result["result_sha256"],
            "transport": "wss",
        }, sort_keys=True))
    finally:
        stream.close()


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Bounded worker client for the MatrixFlow eight-worker tunnel test."""
from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import secrets
import socket
import ssl
import sys
import time
from urllib.parse import quote, urlsplit


class IPv4HTTPSConnection(http.client.HTTPSConnection):
    def connect(self) -> None:
        addresses = socket.getaddrinfo(
            self.host, self.port, socket.AF_INET, socket.SOCK_STREAM
        )
        last_error = None
        for family, socktype, proto, _canonname, sockaddr in addresses:
            sock = socket.socket(family, socktype, proto)
            try:
                sock.settimeout(self.timeout)
                sock.connect(sockaddr)
                self.sock = self._context.wrap_socket(sock, server_hostname=self.host)
                return
            except OSError as exc:
                last_error = exc
                sock.close()
        if last_error is not None:
            raise last_error
        raise OSError(f"No IPv4 address available for {self.host}")


def post_json(url, token, path, payload, timeout=20.0):
    parsed = urlsplit(url)
    conn = IPv4HTTPSConnection(
        parsed.hostname, parsed.port or 443,
        timeout=timeout, context=ssl.create_default_context()
    )
    body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    started = time.perf_counter_ns()
    try:
        conn.request("POST", path, body=body, headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "Accept": "application/json",
            "Connection": "close",
        })
        response = conn.getresponse()
        raw = response.read(64 * 1024)
        elapsed_ms = (time.perf_counter_ns() - started) / 1_000_000
        data = json.loads(raw)
        if response.status != 200:
            raise RuntimeError(f"POST {path} returned HTTP {response.status}: {data}")
        return data, elapsed_ms
    finally:
        conn.close()


def get_json(url, token, path, timeout=30.0):
    parsed = urlsplit(url)
    conn = IPv4HTTPSConnection(
        parsed.hostname, parsed.port or 443,
        timeout=timeout, context=ssl.create_default_context()
    )
    started = time.perf_counter_ns()
    try:
        conn.request("GET", path, headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/json",
            "Connection": "close",
        })
        response = conn.getresponse()
        raw = response.read(64 * 1024)
        elapsed_ms = (time.perf_counter_ns() - started) / 1_000_000
        data = json.loads(raw)
        if response.status not in (200, 202):
            raise RuntimeError(f"GET {path} returned HTTP {response.status}: {data}")
        return response.status, data, elapsed_ms
    finally:
        conn.close()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True)
    parser.add_argument("--token", required=True)
    parser.add_argument("--worker-id", required=True)
    parser.add_argument("--timeout", type=float, default=25.0)
    args = parser.parse_args()

    if not args.url.startswith("https://"):
        parser.error("gateway URL must use HTTPS")
    if len(args.token) < 32:
        parser.error("token is too short")

    worker_id = args.worker_id
    worker_started = time.perf_counter_ns()
    try:
        _, register_ms = post_json(
            args.url, args.token, "/v1/register",
            {"worker_id": worker_id, "cpu_count": 1},
            timeout=args.timeout,
        )
        poll_path = f"/v1/poll?worker_id={quote(worker_id)}&wait=22"
        status, task_response, poll_ms = get_json(
            args.url, args.token, poll_path, timeout=args.timeout + 5
        )
        if status != 200 or task_response.get("task_ready") is not True:
            raise RuntimeError(f"broadcast task not ready: {task_response}")

        task = task_response["task"]
        compute_started = time.perf_counter_ns()
        payload = __import__("base64").b64decode(task["payload_b64"], validate=True)
        if len(payload) != task["payload_bytes"]:
            raise RuntimeError("broadcast payload length mismatch")
        payload_sha256 = hashlib.sha256(payload).hexdigest()
        if payload_sha256 != task["payload_sha256"]:
            raise RuntimeError("broadcast payload checksum mismatch")

        # Small deterministic CPU work: repeated SHA-256 over an 8 KiB broadcast block.
        digest = b"MFRC-WORKER-v1"
        for _ in range(128):
            digest = hashlib.sha256(payload + digest).digest()
        work_sha256 = digest.hex()
        compute_ms = (time.perf_counter_ns() - compute_started) / 1_000_000

        ack, result_ms = post_json(
            args.url, args.token, "/v1/result",
            {
                "worker_id": worker_id,
                "task_id": task["task_id"],
                "payload_sha256": payload_sha256,
                "work_sha256": work_sha256,
                "client_timing": {
                    "register_rtt_ms": round(register_ms, 3),
                    "task_wait_ms": round(poll_ms, 3),
                    "compute_ms": round(compute_ms, 3),
                },
            },
            timeout=args.timeout,
        )
        total_ms = (time.perf_counter_ns() - worker_started) / 1_000_000
        if ack.get("accepted") is not True:
            raise RuntimeError(f"gateway did not accept result: {ack}")

        timing_ack, _timing_post_ms = post_json(
            args.url, args.token, "/v1/timing",
            {
                "worker_id": worker_id,
                "task_id": task["task_id"],
                "result_rtt_ms": round(result_ms, 3),
                "worker_total_ms": round(total_ms, 3),
            },
            timeout=args.timeout,
        )
        if timing_ack.get("timing_accepted") is not True:
            raise RuntimeError(f"gateway did not accept timing metrics: {timing_ack}")

        print(f"WORKER_ID={worker_id}")
        print("WORKER_REGISTER=PASS")
        print("BROADCAST_RECEIVE=PASS")
        print(f"PAYLOAD_BYTES={len(payload)}")
        print(f"PAYLOAD_SHA256={payload_sha256}")
        print(f"COMPUTE_MS={compute_ms:.3f}")
        print(f"REGISTER_RTT_MS={register_ms:.3f}")
        print(f"TASK_POLL_RTT_MS={poll_ms:.3f}")
        print(f"RESULT_POST_RTT_MS={result_ms:.3f}")
        print(f"WORKER_TOTAL_MS={total_ms:.3f}")
        print("WORKER_RESULT_ACK=PASS")
        return 0
    except Exception as exc:
        print(f"WORKER_FAIL worker={worker_id} reason={type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

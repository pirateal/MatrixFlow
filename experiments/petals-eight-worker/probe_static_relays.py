#!/usr/bin/env python3
"""Measure TCP reachability/handshake latency to MatrixFlow's static libp2p relays.

This is a routing diagnostic, not an end-to-end Petals throughput benchmark.
A successful TCP handshake only proves the relay port is reachable; it does not
prove the later libp2p circuit or peer-to-peer stream has the same latency.
"""
from __future__ import annotations

import json
import os
import platform
import re
import socket
import statistics
import time
from pathlib import Path

ADDRESS_RE = re.compile(
    r"^/ip4/(?P<host>[^/]+)/tcp/(?P<port>\d+)/p2p/(?P<peer>[^/]+)$"
)
ATTEMPTS = max(1, int(os.environ.get("MFC_RELAY_PROBE_ATTEMPTS", "7")))
TIMEOUT = max(0.2, float(os.environ.get("MFC_RELAY_PROBE_TIMEOUT", "2.0")))


def probe(address: str) -> dict:
    match = ADDRESS_RE.match(address.strip())
    if not match:
        return {"address": address, "reachable": False, "error": "unsupported_multiaddr"}
    host = match.group("host")
    port = int(match.group("port"))
    times_ms = []
    errors = []
    for _ in range(ATTEMPTS):
        started = time.perf_counter()
        try:
            with socket.create_connection((host, port), timeout=TIMEOUT):
                times_ms.append((time.perf_counter() - started) * 1000.0)
        except OSError as exc:
            errors.append(f"{type(exc).__name__}: {exc}")
    result = {
        "address": address,
        "host": host,
        "port": port,
        "peer_id": match.group("peer"),
        "attempts": ATTEMPTS,
        "successful_connects": len(times_ms),
        "reachable": bool(times_ms),
        "tcp_connect_ms": times_ms,
        "median_tcp_connect_ms": statistics.median(times_ms) if times_ms else None,
        "min_tcp_connect_ms": min(times_ms) if times_ms else None,
        "errors": errors[:3],
    }
    return result


def main() -> int:
    role = os.environ.get("MF_RELAY_PROBE_ROLE", "unspecified")
    addresses = [
        item.strip()
        for item in os.environ.get("MFC_STATIC_RELAY_ADDRESSES", "").split(",")
        if item.strip()
    ]
    results = [probe(address) for address in addresses]
    reachable = [item for item in results if item["reachable"]]
    best = min(
        reachable,
        key=lambda item: item["median_tcp_connect_ms"],
        default=None,
    )
    report = {
        "role": role,
        "model": os.environ.get("MODEL_NAME"),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "attempts_per_relay": ATTEMPTS,
        "timeout_seconds": TIMEOUT,
        "relay_count": len(results),
        "reachable_count": len(reachable),
        "best_relay_by_tcp_handshake": best,
        "results": sorted(
            results,
            key=lambda item: (
                item["median_tcp_connect_ms"]
                if item["median_tcp_connect_ms"] is not None
                else float("inf")
            ),
        ),
        "interpretation": (
            "TCP connect timing is a first-pass reachability/latency proxy only. "
            "Validate the chosen relay with a real Petals inference request."
        ),
    }
    filename = f"petals-relay-probe-{role}.json"
    Path(filename).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("MFC_RELAY_PROBE=" + json.dumps(report, sort_keys=True), flush=True)
    if best:
        print(
            "MFC_RELAY_PROBE_BEST="
            f"role={role} host={best['host']} "
            f"median_tcp_connect_ms={best['median_tcp_connect_ms']:.3f}",
            flush=True,
        )
    else:
        print(f"MFC_RELAY_PROBE_NO_REACHABLE_RELAYS role={role}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

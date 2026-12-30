#!/usr/bin/env python3
"""Measure whether a GitHub-hosted worker can reserve Petals/libp2p relay circuits.

This is a reachability qualification probe, not an inference benchmark. A worker
is eligible for the primary pool only when it obtains at least one visible
/p2p-circuit address through the same static relay set used by Petals.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
from pathlib import Path


def env_required(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise RuntimeError(f"missing environment variable {name}")
    return value


async def probe(timeout_seconds: int) -> dict:
    # Install the same multiaddr compatibility layer and P2P options used by
    # the Petals DHT adapter before constructing the operational P2P node.
    import ipfs_hivemind_patch  # noqa: F401
    from hivemind import P2P
    from multiaddr import Multiaddr

    bootstrap = env_required("BOOTSTRAP_PEER")
    relay_text = env_required("MFC_STATIC_RELAY_ADDRESSES")
    relay_addresses = [x.strip() for x in relay_text.split(",") if x.strip()]
    if not relay_addresses:
        raise RuntimeError("no static relay addresses configured")

    p2p = None
    result = {
        "worker_id": env_required("WORKER_ID"),
        "peer_id": None,
        "circuit_count": 0,
        "peer_count": 0,
        "relay_peer_ids": [],
        "visible_addresses": [],
        "probe_seconds": 0.0,
        "error": None,
    }
    started = time.monotonic()
    try:
        p2p = await P2P.create(
            initial_peers=[bootstrap],
            trusted_relays=[Multiaddr(x) for x in relay_addresses],
            use_relay=True,
            use_auto_relay=True,
            host_maddrs=["/ip4/0.0.0.0/tcp/0"],
            announce_maddrs=None,
            identity_path=None,
            startup_timeout=180,
            force_reachability="private",
            dht_mode="client",
            auto_nat=True,
            nat_port_map=True,
            idle_timeout=180,
            conn_manager=True,
            tls=True,
        )
        result["peer_id"] = str(p2p.peer_id)
        deadline = asyncio.get_running_loop().time() + timeout_seconds
        while asyncio.get_running_loop().time() < deadline:
            visible = [str(x) for x in await p2p.get_visible_maddrs(latest=True)]
            peers = await p2p.list_peers()
            circuits = [x for x in visible if "/p2p-circuit/" in x]
            result["visible_addresses"] = visible
            result["peer_count"] = len(peers)
            result["circuit_count"] = len(circuits)
            result["relay_peer_ids"] = [str(x.peer_id) for x in peers]
            print(
                f"MFC_RELAY_PROBE_STATUS worker={result['worker_id']} "
                f"peers={result['peer_count']} circuits={result['circuit_count']}",
                flush=True,
            )
            if circuits:
                break
            await asyncio.sleep(3)
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}:{str(exc)[:500]}"
    finally:
        result["probe_seconds"] = round(time.monotonic() - started, 3)
        if p2p is not None:
            try:
                await p2p.shutdown()
            except Exception as exc:
                result["shutdown_error"] = f"{type(exc).__name__}:{str(exc)[:200]}"
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--timeout-seconds", type=int, default=45)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    result = asyncio.run(probe(args.timeout_seconds))
    output = args.output or f"petals-relay-{result['worker_id']}.json"
    Path(output).write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("MFC_PETALS_RELAY_PROBE=" + json.dumps(result, sort_keys=True), flush=True)
    print(f"MFC_PETALS_RELAY_CIRCUIT_COUNT={result['circuit_count']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

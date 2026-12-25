#!/usr/bin/env python3
"""Two-runner test: IPFS-bootstrapped libp2p transport + Petals DHT peers."""
from __future__ import annotations

import hashlib
import json
import os
import socket
import time

from hivemind import get_dht_time
from ipfs_hivemind_patch import MatrixFlowIPFSDHT

BOOTSTRAP = (
    "/dns/bootstrap1.petals.dev/tcp/31337/p2p/"
    "QmedTaZXmULqwspJXz44SsPZyTNKxhnnFvYRajfH7MGhCY"
)
ROLE = os.environ["MF_ROLE"]
KEY = os.environ["MF_DHT_KEY"]
PAYLOAD_KEY = KEY + "-binary"
DONE_KEY = KEY + "-done"


def main():
    dht = MatrixFlowIPFSDHT(
        initial_peers=[BOOTSTRAP],
        start=True,
        client_mode=True,
        use_relay=True,
        use_auto_relay=True,
        startup_timeout=180,
        host_maddrs=["/ip4/0.0.0.0/tcp/0"],
        force_reachability="private",
        dht_mode="client",
    )
    try:
        print("ROLE=" + ROLE, flush=True)
        print("HIVEMIND_DHT_PEER_ID=" + str(dht.peer_id), flush=True)
        print("HIVEMIND_CLIENT_MODE=" + str(dht.client_mode), flush=True)
        addresses = [str(addr) for addr in dht.get_visible_maddrs()]
        circuits = [addr for addr in addresses if "/p2p-circuit/" in addr]
        print("IPFS_VISIBLE_MADDRS=" + json.dumps(addresses), flush=True)
        print("IPFS_RELAY_CIRCUIT_COUNT=" + str(len(circuits)), flush=True)
        if not circuits:
            raise RuntimeError("DHT transport published no public relay circuit addresses")

        if ROLE == "worker-a":
            payload = bytes((i * 73 + 19) & 0xFF for i in range(64 * 1024))
            digest = hashlib.sha256(payload).hexdigest()
            record = {
                "role": ROLE,
                "peer_id": str(dht.peer_id),
                "addresses": addresses,
                "host": socket.gethostname(),
                "payload_bytes": len(payload),
                "payload_sha256": digest,
            }
            if not dht.store(KEY, record, expiration_time=get_dht_time() + 240):
                raise RuntimeError("Hivemind DHT rejected Worker A's route record")
            if not dht.store(PAYLOAD_KEY, payload, expiration_time=get_dht_time() + 240):
                raise RuntimeError("Hivemind DHT rejected the binary activation payload")
            print("WORKER_A_PUBLISHED_ROUTE=PASS", flush=True)
            print("WORKER_A_PUBLISHED_BINARY_BYTES=" + str(len(payload)), flush=True)

            deadline = time.monotonic() + 180
            while time.monotonic() < deadline:
                result = dht.get(DONE_KEY)
                if result is not None and result.value.get("ok"):
                    print("WORKER_A_RECEIVED_ACK=PASS", flush=True)
                    return
                time.sleep(2)
            raise TimeoutError("Worker A did not receive Worker B's completion record")

        deadline = time.monotonic() + 180
        record = None
        while time.monotonic() < deadline:
            result = dht.get(KEY)
            if result is not None:
                record = result.value
                break
            time.sleep(2)
        if not record or record.get("role") != "worker-a":
            raise RuntimeError("Worker B could not retrieve Worker A's Petals DHT route record")

        payload_result = dht.get(PAYLOAD_KEY)
        if payload_result is None or not isinstance(payload_result.value, bytes):
            raise RuntimeError("Worker B could not retrieve Worker A's binary payload")
        payload = payload_result.value
        digest = hashlib.sha256(payload).hexdigest()
        if len(payload) != record["payload_bytes"] or digest != record["payload_sha256"]:
            raise RuntimeError("Worker B received a corrupt/truncated binary payload")

        print("WORKER_A_PEER_ID=" + record["peer_id"], flush=True)
        print("WORKER_A_RELAY_CIRCUITS=" + str(sum("/p2p-circuit/" in x for x in record["addresses"])), flush=True)
        print("WORKER_B_RETRIEVED_BINARY_BYTES=" + str(len(payload)), flush=True)
        print("WORKER_B_BINARY_SHA256=" + digest, flush=True)
        print("IPFS_BOOTSTRAPPED_PETALS_DHT_BINARY=PASS", flush=True)

        if not dht.store(
            DONE_KEY,
            {"ok": True, "bytes": len(payload), "sha256": digest},
            expiration_time=get_dht_time() + 180,
        ):
            raise RuntimeError("Worker B could not publish its acknowledgement")
        print("WORKER_B_ACK_PUBLISHED=PASS", flush=True)
    finally:
        dht.shutdown()


if __name__ == "__main__":
    main()

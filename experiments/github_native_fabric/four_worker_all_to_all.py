#!/usr/bin/env python3
"""Four-worker all-to-all artifact exchange; CPU-only, integrity checked."""
import argparse
import hashlib
import json
import os
import pathlib
import time
import urllib.request

ROLES = ("a", "b", "c", "d")


def payload_for(role, size):
    seed = ("MatrixFlow-four-worker-v1-" + role).encode()
    out = bytearray()
    counter = 0
    while len(out) < size:
        out.extend(hashlib.sha256(seed + counter.to_bytes(8, "big")).digest())
        counter += 1
    return bytes(out[:size])


def wait_for(names, timeout):
    token = os.environ["GITHUB_TOKEN"]
    repo = os.environ["GITHUB_REPOSITORY"]
    run = os.environ["GITHUB_RUN_ID"]
    url = f"https://api.github.com/repos/{repo}/actions/runs/{run}/artifacts?per_page=100"
    wanted = set(names)
    deadline = time.monotonic() + timeout
    start = time.perf_counter()
    polls = 0
    while time.monotonic() < deadline:
        req = urllib.request.Request(url, headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        })
        with urllib.request.urlopen(req, timeout=20) as response:
            data = json.load(response)
        present = {x["name"] for x in data.get("artifacts", []) if not x.get("expired")}
        polls += 1
        if wanted.issubset(present):
            print(f"RENDEZVOUS_COMPLETE artifacts={len(wanted)} discovery_seconds={time.perf_counter()-start:.6f} polls={polls}")
            return
        time.sleep(2)
    raise TimeoutError(f"Timed out waiting for artifacts: {sorted(wanted-present)}")


def main():
    p = argparse.ArgumentParser()
    s = p.add_subparsers(dest="cmd", required=True)
    q = s.add_parser("prepare")
    q.add_argument("--role", choices=ROLES, required=True)
    q.add_argument("--size-mib", type=int, default=4)
    q.add_argument("--out", default="out")
    q = s.add_parser("wait")
    q.add_argument("--names", required=True)
    q.add_argument("--timeout", type=int, default=300)
    q = s.add_parser("receive")
    q.add_argument("--role", choices=ROLES, required=True)
    q.add_argument("--directory", default="incoming")
    q.add_argument("--out", default="receipt")
    q = s.add_parser("verify")
    q.add_argument("--role", choices=ROLES, required=True)
    q.add_argument("--directory", default="receipts")
    a = p.parse_args()

    if a.cmd == "prepare":
        if not 1 <= a.size_mib <= 64:
            raise SystemExit("size-mib must be 1..64")
        start = time.perf_counter()
        data = payload_for(a.role, a.size_mib * 1024 * 1024)
        generation = time.perf_counter() - start
        start = time.perf_counter()
        digest = hashlib.sha256(data).hexdigest()
        hash_time = time.perf_counter() - start
        out = pathlib.Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / f"payload-{a.role}.bin").write_bytes(data)
        (out / f"manifest-{a.role}.json").write_text(json.dumps({
            "protocol": "MF-4CPU-ARTIFACT-ALLTOALL-v1",
            "role": a.role, "bytes": len(data), "sha256": digest,
            "pattern": "deterministic_sha256_counter_stream"
        }, indent=2))
        print(f"PAYLOAD_READY role={a.role} bytes={len(data)} generation_seconds={generation:.6f} sha256_seconds={hash_time:.6f} sha256={digest}")
    elif a.cmd == "wait":
        wait_for(a.names.split(","), a.timeout)
    elif a.cmd == "receive":
        directory = pathlib.Path(a.directory)
        received = []
        for peer in ROLES:
            if peer == a.role:
                continue
            manifest = json.loads((directory / f"manifest-{peer}.json").read_text())
            start = time.perf_counter()
            data = (directory / f"payload-{peer}.bin").read_bytes()
            read_time = time.perf_counter() - start
            start = time.perf_counter()
            digest = hashlib.sha256(data).hexdigest()
            hash_time = time.perf_counter() - start
            if manifest["role"] != peer or manifest["bytes"] != len(data) or manifest["sha256"] != digest:
                raise SystemExit(f"INTEGRITY_FAILURE receiver={a.role} sender={peer}")
            received.append({"sender": peer, "bytes": len(data), "sha256": digest})
            print(f"EDGE_VERIFIED receiver={a.role} sender={peer} bytes={len(data)} read_seconds={read_time:.6f} sha256_seconds={hash_time:.6f} sha256={digest}")
        out = pathlib.Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / f"ack-{a.role}.json").write_text(json.dumps({
            "receiver": a.role, "verified": received
        }, indent=2))
        print(f"RECEIVE_COMPLETE receiver={a.role} verified_peers={len(received)}")
    else:
        directory = pathlib.Path(a.directory)
        own = json.loads(pathlib.Path(f"out/manifest-{a.role}.json").read_text())
        acknowledged = set()
        for peer in ROLES:
            if peer == a.role:
                continue
            receipt = json.loads((directory / f"ack-{peer}.json").read_text())
            if receipt["receiver"] != peer:
                raise SystemExit(f"BAD_RECEIPT receiver={peer}")
            matches = [x for x in receipt["verified"] if x["sender"] == a.role]
            if len(matches) != 1 or matches[0]["sha256"] != own["sha256"] or matches[0]["bytes"] != own["bytes"]:
                raise SystemExit(f"ACK_MISSING_OR_INVALID sender={a.role} receiver={peer}")
            acknowledged.add(peer)
        if len(acknowledged) != 3:
            raise SystemExit("Not all peers acknowledged this worker's payload")
        print(f"ALL_TO_ALL_VERIFIED worker={a.role} peers={','.join(sorted(acknowledged))} directed_edges=3 payload_bytes={own['bytes']}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Five-node MatrixFlow FP4 packet fabric over GitHub Actions artifacts.

Artifacts are a store-and-forward transport, not a coherent shared cache or RDMA.
Each node independently packs, publishes, receives, and verifies FP4 lattice data.
"""
import argparse, hashlib, json, os, pathlib, time, urllib.request

ROLES = "abcde"
PROTO = "matrixflow.fp4-five-node-fabric.v1"

def payload(n, src, dst):
    # Deterministic packed FP4 stream: two 4-bit lattice values per byte.
    seed = ("MatrixFlow|FP4|Z16|GF2|" + src + "|" + dst).encode()
    out = bytearray()
    i = 0
    while len(out) < n:
        out.extend(hashlib.sha256(seed + i.to_bytes(8, "little")).digest())
        i += 1
    return bytes(out[:n])

def api_artifacts():
    token = os.environ["GITHUB_TOKEN"]
    repo = os.environ["GITHUB_REPOSITORY"]
    run = os.environ["GITHUB_RUN_ID"]
    url = f"https://api.github.com/repos/{repo}/actions/runs/{run}/artifacts?per_page=100"
    req = urllib.request.Request(url, headers={
        "Authorization": "Bearer " + token,
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28"})
    with urllib.request.urlopen(req, timeout=15) as response:
        return [x for x in json.load(response).get("artifacts", []) if not x.get("expired")]

def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("prepare")
    q.add_argument("--role", choices=list(ROLES), required=True)
    q.add_argument("--size-mib", type=int, default=1)
    q.add_argument("--out", default="out")
    q = sub.add_parser("wait")
    q.add_argument("--role", choices=list(ROLES), required=True)
    q.add_argument("--timeout", type=int, default=300)
    q = sub.add_parser("verify")
    q.add_argument("--role", choices=list(ROLES), required=True)
    q.add_argument("--size-mib", type=int, default=1)
    q.add_argument("--inbound", default="inbound")
    a = p.parse_args()

    if a.cmd == "wait":
        expected = {"mf-5w-" + r for r in ROLES if r != a.role}
        deadline = time.monotonic() + a.timeout
        polls = 0
        while time.monotonic() < deadline:
            names = {x["name"] for x in api_artifacts()}
            polls += 1
            if expected <= names:
                print(f"FABRIC_PEERS_READY role={a.role} peers=4 polls={polls}")
                return
            time.sleep(3)
        raise SystemExit("PEER_TIMEOUT missing=" + repr(sorted(expected - names)))

    n = a.size_mib * 1024 * 1024
    if not 1 <= a.size_mib <= 8:
        raise SystemExit("size-mib must be 1..8")
    if a.cmd == "prepare":
        root = pathlib.Path(a.out)
        root.mkdir(parents=True, exist_ok=True)
        manifest = {"protocol": PROTO, "sender": a.role, "bytes_per_edge": n, "messages": {}}
        for dst in ROLES:
            if dst == a.role:
                continue
            data = payload(n, a.role, dst)
            filename = "to-" + dst + ".fp4"
            (root / filename).write_bytes(data)
            manifest["messages"][dst] = {"file": filename, "bytes": len(data),
                                          "sha256": hashlib.sha256(data).hexdigest(),
                                          "encoding": "two FP4 nodes per byte"}
        (root / "manifest.json").write_text(json.dumps(manifest, indent=2))
        print(f"FP4_PACKED_MESSAGES_READY role={a.role} peers=4 bytes_per_edge={n} total_outbound={4*n}")
        return

    root = pathlib.Path(a.inbound)
    verified = 0
    total = 0
    for src in ROLES:
        if src == a.role:
            continue
        folder = root / ("mf-5w-" + src)
        manifest = json.loads((folder / "manifest.json").read_text())
        if manifest.get("protocol") != PROTO or manifest.get("sender") != src:
            raise SystemExit("Invalid protocol/sender " + src)
        item = manifest["messages"].get(a.role)
        if not item or item["bytes"] != n:
            raise SystemExit("Missing or wrong-size edge " + src + "->" + a.role)
        data = (folder / item["file"]).read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if len(data) != n or digest != item["sha256"] or data != payload(n, src, a.role):
            raise SystemExit("FP4 packet integrity failure " + src + "->" + a.role)
        print(f"FP4_EDGE_PASS {src}->{a.role} bytes={n} sha256={digest}")
        verified += 1
        total += len(data)
    print(f"FIVE_NODE_ALL_TO_ALL_PASS role={a.role} inbound_edges={verified} inbound_bytes={total}")

if __name__ == "__main__":
    main()

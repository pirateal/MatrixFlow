#!/usr/bin/env python3
"""CPU-only GitHub Actions artifact-mediated bidirectional exchange with timing."""
import argparse, hashlib, json, os, pathlib, time, urllib.request


def sha(data):
    start = time.perf_counter()
    value = hashlib.sha256(data).hexdigest()
    return value, time.perf_counter() - start


def make_payload(size, role):
    # Deterministic high-entropy test stream; not a cryptographic RNG.
    seed = ("MatrixFlow-FDX-v2-role-" + role).encode()
    chunks = []
    counter = 0
    total = 0
    while total < size:
        block = hashlib.sha256(seed + counter.to_bytes(8, "big")).digest()
        chunks.append(block)
        total += len(block)
        counter += 1
    return b"".join(chunks)[:size]


def api_artifact_exists(name, timeout):
    token, repo, run = os.environ["GITHUB_TOKEN"], os.environ["GITHUB_REPOSITORY"], os.environ["GITHUB_RUN_ID"]
    url = f"https://api.github.com/repos/{repo}/actions/runs/{run}/artifacts?per_page=100"
    deadline, started, polls = time.monotonic() + timeout, time.perf_counter(), 0
    while time.monotonic() < deadline:
        req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28"})
        with urllib.request.urlopen(req, timeout=20) as response:
            payload = json.load(response)
        polls += 1
        if any(x.get("name") == name and not x.get("expired") for x in payload.get("artifacts", [])):
            print(f"ARTIFACT_AVAILABLE name={name} discovery_seconds={time.perf_counter()-started:.6f} polls={polls}")
            return
        time.sleep(2)
    raise TimeoutError(f"Timed out waiting for artifact {name}")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("prepare"); q.add_argument("--role", choices=["a", "b"], required=True); q.add_argument("--size-mib", type=int, default=4); q.add_argument("--out", default="out")
    q = sub.add_parser("wait"); q.add_argument("--name", required=True); q.add_argument("--timeout", type=int, default=240)
    q = sub.add_parser("respond"); q.add_argument("--role", choices=["a", "b"], required=True); q.add_argument("--peer-dir", default="peer"); q.add_argument("--out", default="response")
    q = sub.add_parser("verify-response"); q.add_argument("--role", choices=["a", "b"], required=True); q.add_argument("--peer-dir", default="peer-response"); q.add_argument("--own-dir", default="out")
    a = p.parse_args()
    if a.cmd == "wait":
        api_artifact_exists(a.name, a.timeout); return
    if a.cmd == "prepare":
        if not 1 <= a.size_mib <= 64: raise SystemExit("size-mib must be 1..64")
        started = time.perf_counter(); size = a.size_mib * 1024 * 1024
        data = make_payload(size, a.role); generation_s = time.perf_counter() - started
        digest, hash_s = sha(data)
        d = pathlib.Path(a.out); d.mkdir(parents=True, exist_ok=True); (d / "payload.bin").write_bytes(data)
        manifest = {"protocol":"MF-GITHUB-ARTIFACT-FDX-v2","role":a.role,"bytes":size,"payload_pattern":"deterministic_sha256_counter_stream","sha256":digest}
        (d / "manifest.json").write_text(json.dumps(manifest, indent=2))
        print(f"PAYLOAD_READY role={a.role} bytes={size} raw_mib={size/1048576:.2f} generation_seconds={generation_s:.6f} sha256_seconds={hash_s:.6f} sha256={digest}")
        return
    if a.cmd == "respond":
        peer = "b" if a.role == "a" else "a"; d = pathlib.Path(a.peer_dir)
        m = json.loads((d / "manifest.json").read_text())
        started = time.perf_counter(); data = (d / "payload.bin").read_bytes(); read_s = time.perf_counter() - started
        peer_hash, peer_hash_s = sha(data)
        if peer_hash != m["sha256"] or m["role"] != peer: raise SystemExit("Peer payload integrity/identity failure")
        started = time.perf_counter(); transformed = bytes(x ^ 0xA5 for x in data[::-1]); transform_s = time.perf_counter() - started
        digest, hash_s = sha(transformed)
        out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True); (out / "response.bin").write_bytes(transformed)
        rm = {"protocol":"MF-GITHUB-ARTIFACT-FDX-v2","role":a.role,"responding_to":peer,"input_sha256":m["sha256"],"bytes":len(transformed),"sha256":digest}
        (out / "manifest.json").write_text(json.dumps(rm, indent=2))
        print(f"RESPONSE_READY role={a.role} received_from={peer} bytes={len(data)} read_seconds={read_s:.6f} peer_sha256_seconds={peer_hash_s:.6f} transform_seconds={transform_s:.6f} response_sha256_seconds={hash_s:.6f}")
        return
    peer = "b" if a.role == "a" else "a"; d = pathlib.Path(a.peer_dir)
    m = json.loads((d / "manifest.json").read_text()); data = (d / "response.bin").read_bytes()
    own_d = pathlib.Path(a.own_dir); own = json.loads((own_d / "manifest.json").read_text()); own_data = (own_d / "payload.bin").read_bytes()
    expected = bytes(x ^ 0xA5 for x in own_data[::-1]); digest, hash_s = sha(data)
    if m["role"] != peer or m["responding_to"] != a.role: raise SystemExit("Response peer identity mismatch")
    if m["input_sha256"] != own["sha256"] or len(data) != m["bytes"] or digest != m["sha256"] or data != expected: raise SystemExit("Response transform, length or checksum mismatch")
    print(f"BIDIRECTIONAL_RESPONSE_VERIFIED receiver={a.role} sender={peer} bytes={len(data)} raw_mib={len(data)/1048576:.2f} verify_sha256_seconds={hash_s:.6f} sha256={digest}")


if __name__ == "__main__":
    main()

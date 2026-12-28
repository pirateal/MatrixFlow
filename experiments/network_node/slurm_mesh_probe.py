#!/usr/bin/env python3
"""Four-runner authenticated UDP mesh reachability probe.

Revision: corrected workflow expression wiring; no change to probe protocol.

GitHub issue comments carry signed endpoint announcements only. Test datagrams
travel directly between runner UDP sockets; no datagram payload is relayed.
"""
import argparse
import hashlib
import hmac
import json
import os
import secrets
import socket
import struct
import time
import urllib.request
from pathlib import Path

API = "https://api.github.com"
ISSUE = 526
WORKERS = {"mf-slurm-01", "mf-slurm-02", "mf-slurm-03", "mf-slurm-04"}
STUN_HOST, STUN_PORT = "stun.l.google.com", 19302
COOKIE_INT = 0x2112A442
COOKIE = struct.pack("!I", COOKIE_INT)


def api(method, url, token, data=None):
    body = None if data is None else json.dumps(data).encode()
    req = urllib.request.Request(url, data=body, method=method, headers={
        "Accept": "application/vnd.github+json",
        "Authorization": "Bearer " + token,
        "X-GitHub-Api-Version": "2022-11-28",
        "Content-Type": "application/json",
        "User-Agent": "MatrixFlow-Slurm-Mesh-Probe",
    })
    with urllib.request.urlopen(req, timeout=15) as response:
        raw = response.read()
        return json.loads(raw) if raw else {}


def stun_discover(sock):
    tx = secrets.token_bytes(12)
    sock.sendto(struct.pack("!HH", 1, 0) + COOKIE + tx,
                (socket.gethostbyname(STUN_HOST), STUN_PORT))
    deadline = time.monotonic() + 8
    while time.monotonic() < deadline:
        sock.settimeout(max(.1, deadline - time.monotonic()))
        data, _ = sock.recvfrom(2048)
        if len(data) < 20:
            continue
        typ, length = struct.unpack("!HH", data[:4])
        if typ != 0x0101 or data[4:8] != COOKIE or data[8:20] != tx:
            continue
        pos, end = 20, min(len(data), 20 + length)
        while pos + 4 <= end:
            attr, size = struct.unpack("!HH", data[pos:pos+4])
            value = data[pos+4:pos+4+size]
            if attr == 0x0020 and size >= 8 and value[1] == 1:
                port = struct.unpack("!H", value[2:4])[0] ^ (COOKIE_INT >> 16)
                ipraw = bytes(a ^ b for a, b in zip(value[4:8], COOKIE))
                return socket.inet_ntop(socket.AF_INET, ipraw), port
            if attr == 1 and size >= 8 and value[1] == 1:
                return socket.inet_ntop(socket.AF_INET, value[4:8]), struct.unpack("!H", value[2:4])[0]
            pos += 4 + ((size + 3) & ~3)
    raise TimeoutError("STUN endpoint discovery timed out")


def sign_record(record, key):
    raw = json.dumps(record, sort_keys=True, separators=(",", ":")).encode()
    return hmac.new(key, raw, hashlib.sha256).hexdigest()


def make_packet(session, src, dst, seq, key):
    record = {"session": session, "src": src, "dst": dst, "seq": seq,
              "payload": hashlib.sha256(f"{session}:{src}:{dst}:{seq}".encode()).hexdigest()}
    record["mac"] = sign_record(record, key)
    return json.dumps(record, sort_keys=True, separators=(",", ":")).encode()


def verify_packet(raw, session, worker, key):
    try:
        record = json.loads(raw)
        mac = record.pop("mac")
        return (record["session"] == session and record["dst"] == worker
                and hmac.compare_digest(mac, sign_record(record, key))), record
    except Exception:
        return False, {}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--worker-id", required=True, choices=sorted(WORKERS))
    p.add_argument("--duration-seconds", type=int, default=20)
    args = p.parse_args()
    worker = args.worker_id
    session = os.environ["GITHUB_RUN_ID"]
    token = os.environ["GITHUB_TOKEN"]
    repo = os.environ["GITHUB_REPOSITORY"]
    key = bytes.fromhex(os.environ["MF_MESH_KEY"])
    root = f"{API}/repos/{repo}"
    comments_url = f"{root}/issues/{ISSUE}/comments?per_page=100&sort=updated&direction=desc"
    out = Path("slurm-mesh-output")
    out.mkdir(exist_ok=True)

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("0.0.0.0", 0))
    local = sock.getsockname()
    mapped = stun_discover(sock)
    record = {"session": session, "worker": worker, "endpoint": list(mapped),
              "local": list(local), "utc": time.time()}
    announcement = {"record": record, "mac": sign_record(record, key)}
    body = "<!-- MFSLURMMESH1 -->\n" + json.dumps(announcement, separators=(",", ":"))
    api("POST", root + f"/issues/{ISSUE}/comments", token, {"body": body})
    print(json.dumps({"event": "endpoint_published", "worker": worker,
                      "mapped_udp": mapped}), flush=True)

    peers = {}
    deadline = time.monotonic() + 75
    while time.monotonic() < deadline and len(peers) < len(WORKERS) - 1:
        for comment in api("GET", comments_url, token):
            text = comment.get("body", "")
            marker = "<!-- MFSLURMMESH1 -->"
            if marker not in text:
                continue
            try:
                item = json.loads(text.split(marker, 1)[1].strip())
                r, mac = item["record"], item["mac"]
                if r.get("session") != session or r.get("worker") not in WORKERS or r["worker"] == worker:
                    continue
                if not hmac.compare_digest(mac, sign_record(r, key)):
                    continue
                peers[r["worker"]] = (r["endpoint"][0], int(r["endpoint"][1]))
            except Exception:
                continue
        if len(peers) < len(WORKERS) - 1:
            time.sleep(2)
    if len(peers) != len(WORKERS) - 1:
        raise SystemExit(f"only discovered {len(peers)} of 3 peers")

    print(json.dumps({"event": "all_peers_discovered", "worker": worker,
                      "peers": peers}), flush=True)
    received = {name: set() for name in peers}
    invalid = 0
    end = time.monotonic() + args.duration_seconds
    seq = 0
    sock.settimeout(.05)
    while time.monotonic() < end:
        seq += 1
        for peer, endpoint in peers.items():
            try:
                sock.sendto(make_packet(session, worker, peer, seq, key), endpoint)
            except OSError:
                pass
        try:
            raw, source = sock.recvfrom(2048)
            ok, item = verify_packet(raw, session, worker, key)
            if ok and item["src"] in peers:
                received[item["src"]].add(int(item["seq"]))
            elif not ok:
                invalid += 1
        except socket.timeout:
            pass
        time.sleep(.1)

    summary = {"worker": worker, "session": session, "peer_count": len(peers),
               "peer_packets": {name: len(values) for name, values in received.items()},
               "all_three_peers_reached": all(received.values()),
               "invalid_packets": invalid, "transport": "direct UDP hole-punch probe"}
    (out / f"{worker}-summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({"event": "summary", **summary}), flush=True)
    if not summary["all_three_peers_reached"]:
        raise SystemExit("direct UDP mesh incomplete")


if __name__ == "__main__":
    main()

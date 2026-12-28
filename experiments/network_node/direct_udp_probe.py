#!/usr/bin/env python3
"""Best-effort direct UDP peer probe for two independent MatrixFlow workers.

GitHub issue comments are used only as an encrypted rendezvous channel. Test
datagrams travel directly between the two discovered public UDP endpoints.
No port scanning, shell execution, or traffic forwarding is performed.
"""
import argparse
import base64
import hashlib
import hmac
import json
import os
import platform
import secrets
import socket
import struct
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

API = "https://api.github.com"
ISSUE = 526
PEERS = {"ubuntu-x64", "ubuntu-arm64"}
STUN_HOST = "stun.l.google.com"
STUN_PORT = 19302
MAGIC = 0x2112A442
COOKIE = struct.pack("!I", MAGIC)


def utc():
    return datetime.now(timezone.utc).isoformat()


def api(method, url, token, data=None):
    body = None if data is None else json.dumps(data).encode()
    req = urllib.request.Request(url, data=body, method=method, headers={
        "Accept": "application/vnd.github+json",
        "Authorization": "Bearer " + token,
        "X-GitHub-Api-Version": "2022-11-28",
        "Content-Type": "application/json",
        "User-Agent": "MatrixFlow-Direct-UDP-Probe",
    })
    with urllib.request.urlopen(req, timeout=15) as response:
        raw = response.read()
        return json.loads(raw) if raw else {}


def crypt(data, key, nonce):
    out = bytearray()
    for block, offset in enumerate(range(0, len(data), 32)):
        stream = hmac.new(key, b"enc" + nonce + struct.pack("!I", block),
                          hashlib.sha256).digest()
        chunk = data[offset:offset + 32]
        out.extend(a ^ b for a, b in zip(chunk, stream))
    return bytes(out)


def seal(obj, key):
    nonce = secrets.token_bytes(16)
    ciphertext = crypt(json.dumps(obj, sort_keys=True).encode(), key, nonce)
    tag = hmac.new(key, b"tag" + nonce + ciphertext, hashlib.sha256).digest()
    return base64.b64encode(nonce + tag + ciphertext).decode()


def unseal(value, key):
    raw = base64.b64decode(value, validate=True)
    if len(raw) < 48:
        raise ValueError("short encrypted rendezvous record")
    nonce, tag, ciphertext = raw[:16], raw[16:48], raw[48:]
    expected = hmac.new(key, b"tag" + nonce + ciphertext, hashlib.sha256).digest()
    if not hmac.compare_digest(tag, expected):
        raise ValueError("rendezvous authentication failed")
    return json.loads(crypt(ciphertext, key, nonce))


def stun_discover(sock):
    transaction = secrets.token_bytes(12)
    request = struct.pack("!HH", 0x0001, 0) + COOKIE + transaction
    server = socket.gethostbyname(STUN_HOST)
    sock.sendto(request, (server, STUN_PORT))
    deadline = time.monotonic() + 6
    while time.monotonic() < deadline:
        sock.settimeout(max(0.1, deadline - time.monotonic()))
        data, _ = sock.recvfrom(2048)
        if len(data) < 20:
            continue
        msg_type, length = struct.unpack("!HH", data[:4])
        if msg_type != 0x0101 or data[4:8] != COOKIE or data[8:20] != transaction:
            continue
        end = min(len(data), 20 + length)
        pos = 20
        while pos + 4 <= end:
            attr, size = struct.unpack("!HH", data[pos:pos + 4])
            value = data[pos + 4:pos + 4 + size]
            if attr == 0x0020 and size >= 8:
                family = value[1]
                port = struct.unpack("!H", value[2:4])[0] ^ (MAGIC >> 16)
                if family == 0x01 and size >= 8:
                    mask = COOKIE
                    ip_bytes = bytes(a ^ b for a, b in zip(value[4:8], mask))
                    return socket.inet_ntop(socket.AF_INET, ip_bytes), port
            if attr == 0x0001 and size >= 8:
                family = value[1]
                port = struct.unpack("!H", value[2:4])[0]
                if family == 0x01:
                    return socket.inet_ntop(socket.AF_INET, value[4:8]), port
            pos += 4 + ((size + 3) & ~3)
    raise TimeoutError("STUN server did not return a mapped IPv4 endpoint")


def comment_payload(body, key):
    marker = "<!-- MFUDP1 "
    start = body.find(marker)
    if start < 0:
        return None
    end = body.find("-->", start)
    if end < 0:
        return None
    try:
        return unseal(body[end + 3:].strip(), key)
    except Exception:
        return None


def packet(key, session, worker, sequence):
    payload = hashlib.sha256(f"MatrixFlow direct UDP probe {session} {worker} {sequence}".encode()).digest() * 8
    record = {
        "session": session, "worker": worker, "sequence": sequence,
        "payload": base64.b64encode(payload).decode(),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }
    raw = json.dumps(record, sort_keys=True).encode()
    record["hmac"] = hmac.new(key, raw, hashlib.sha256).hexdigest()
    return json.dumps(record, sort_keys=True).encode()


def verify_packet(raw, key, session, peer):
    try:
        record = json.loads(raw)
        supplied = record.pop("hmac")
        encoded = json.dumps(record, sort_keys=True).encode()
        expected = hmac.new(key, encoded, hashlib.sha256).hexdigest()
        payload = base64.b64decode(record["payload"], validate=True)
        return (hmac.compare_digest(supplied, expected)
                and record["session"] == session
                and record["worker"] == peer
                and hashlib.sha256(payload).hexdigest() == record["sha256"]), record
    except Exception:
        return False, {}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker-id", required=True, choices=sorted(PEERS))
    parser.add_argument("--duration-seconds", type=int, default=25)
    args = parser.parse_args()

    key = bytes.fromhex(os.environ["MF_RENDEZVOUS_KEY"])
    token = os.environ["GITHUB_TOKEN"]
    repo = os.environ["GITHUB_REPOSITORY"]
    session = os.environ["GITHUB_RUN_ID"]
    worker = args.worker_id
    peer = (PEERS - {worker}).pop()
    root = f"{API}/repos/{repo}"
    comments_url = f"{root}/issues/{ISSUE}/comments?per_page=100&sort=updated&direction=desc"
    out = Path("direct-udp-output")
    out.mkdir(exist_ok=True)

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("0.0.0.0", 0))
    local = sock.getsockname()
    mapped_ip, mapped_port = stun_discover(sock)
    endpoint = {"ip": mapped_ip, "port": mapped_port}
    inventory = {
        "worker": worker, "session": session, "utc": utc(),
        "os": platform.platform(), "machine": platform.machine(),
        "logical_cpus": os.cpu_count(), "local_udp": list(local),
        "stun_mapped_udp": endpoint, "stun_server": f"{STUN_HOST}:{STUN_PORT}",
    }
    (out / f"{worker}-inventory.json").write_text(json.dumps(inventory, indent=2))

    comment_id = None
    deadline = time.monotonic() + 45
    peer_state = None
    while time.monotonic() < deadline and peer_state is None:
        state = {"session": session, "worker": worker, "utc": utc(),
                 "endpoint": endpoint, "inventory": inventory}
        body = f"<!-- MFUDP1 run={session} worker={worker} -->\n" + seal(state, key)
        if comment_id is None:
            created = api("POST", root + f"/issues/{ISSUE}/comments", token, {"body": body})
            comment_id = created["id"]
            print(json.dumps({"event": "rendezvous_published", "worker": worker}), flush=True)
        else:
            api("PATCH", f"{root}/issues/comments/{comment_id}", token, {"body": body})
        for comment in api("GET", comments_url, token):
            state = comment_payload(comment.get("body", ""), key)
            if state and state.get("session") == session and state.get("worker") == peer:
                peer_state = state
                break
        if peer_state is None:
            time.sleep(2)

    if peer_state is None:
        raise SystemExit("peer endpoint was not published before rendezvous timeout")

    peer_endpoint = (peer_state["endpoint"]["ip"], int(peer_state["endpoint"]["port"]))
    print(json.dumps({"event": "peer_endpoint_discovered", "worker": worker,
                      "peer": peer, "endpoint": list(peer_endpoint)}), flush=True)

    received = set()
    sent = 0
    bad = 0
    rtts = []
    send_times = {}
    start = time.monotonic()
    end = start + args.duration_seconds
    next_send = start
    sock.settimeout(0.05)
    while time.monotonic() < end:
        now = time.monotonic()
        if now >= next_send and sent < 80:
            sent += 1
            send_times[sent] = now
            sock.sendto(packet(key, session, worker, sent), peer_endpoint)
            next_send = now + 0.25
        try:
            raw, source = sock.recvfrom(2048)
            ok, record = verify_packet(raw, key, session, peer)
            if ok:
                seq = int(record["sequence"])
                if seq not in received:
                    received.add(seq)
                    print(json.dumps({"event": "direct_packet_verified", "worker": worker,
                        "peer": peer, "sequence": seq, "source": list(source),
                        "bytes": len(raw)}), flush=True)
            else:
                bad += 1
        except socket.timeout:
            pass

    summary = {
        "worker": worker, "peer": peer, "session": session,
        "stun_endpoint": endpoint, "peer_stun_endpoint": peer_endpoint,
        "sent": sent, "received_unique": len(received), "invalid_packets": bad,
        "direct_udp_success": len(received) > 0,
        "transport": "direct UDP after encrypted GitHub issue rendezvous",
        "rendezvous_used_for_datagrams": False,
        "duration_seconds": round(time.monotonic() - start, 2),
    }
    (out / f"{worker}-summary.json").write_text(json.dumps(summary, indent=2))
    sock.close()
    print(json.dumps({"event": "finished", **summary}), flush=True)
    if not received:
        raise SystemExit("no authenticated direct UDP packets received from peer")


if __name__ == "__main__":
    main()

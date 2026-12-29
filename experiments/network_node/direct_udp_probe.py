#!/usr/bin/env python3
"""Coordinated, authenticated direct-UDP NAT traversal probe.

This is a diagnostic only. It does not forward application traffic or replace
the TLS-protected MatrixFlow relay. Public endpoint rendezvous is sealed with
AES-GCM; probe/ack packets use a run-scoped HMAC and contain synthetic payloads.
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
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

API = "https://api.github.com"
ISSUE = 526
PEERS = {"ubuntu-x64", "ubuntu-arm64"}
STUN_HOST = "stun.l.google.com"
STUN_PORT = 19302
MAGIC = 0x2112A442
COOKIE = struct.pack("!I", MAGIC)
RENDEZVOUS_AAD = b"MatrixFlow/direct-udp/rendezvous/v2"
RENDEZVOUS_MARKER = "<!-- MFUDP2 "


def utc():
    return datetime.now(timezone.utc).isoformat()


def api(method, url, token, data=None):
    body = None if data is None else json.dumps(data).encode("utf-8")
    req = urllib.request.Request(url, data=body, method=method, headers={
        "Accept": "application/vnd.github+json",
        "Authorization": "Bearer " + token,
        "X-GitHub-Api-Version": "2022-11-28",
        "Content-Type": "application/json",
        "User-Agent": "MatrixFlow-Direct-UDP-Probe/2",
    })
    with urllib.request.urlopen(req, timeout=15) as response:
        raw = response.read()
        return json.loads(raw) if raw else {}


def seal(obj, key):
    """AES-256-GCM envelope: version byte || 96-bit nonce || ciphertext+tag."""
    if not isinstance(key, bytes) or len(key) != 32:
        raise ValueError("rendezvous key must be exactly 32 bytes")
    nonce = secrets.token_bytes(12)
    plaintext = json.dumps(
        obj, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    ciphertext = AESGCM(key).encrypt(nonce, plaintext, RENDEZVOUS_AAD)
    return base64.b64encode(b"\x02" + nonce + ciphertext).decode("ascii")


def unseal(value, key):
    if not isinstance(key, bytes) or len(key) != 32:
        raise ValueError("rendezvous key must be exactly 32 bytes")
    raw = base64.b64decode(value, validate=True)
    if len(raw) < 1 + 12 + 16 or raw[0] != 2:
        raise ValueError("invalid AES-GCM rendezvous envelope")
    nonce, ciphertext = raw[1:13], raw[13:]
    try:
        plaintext = AESGCM(key).decrypt(nonce, ciphertext, RENDEZVOUS_AAD)
    except InvalidTag as exc:
        raise ValueError("rendezvous authentication failed") from exc
    return json.loads(plaintext.decode("utf-8"))


def stun_discover(sock):
    """Obtain the server-reflexive IPv4 UDP endpoint using RFC 5389 Binding."""
    transaction = secrets.token_bytes(12)
    request = struct.pack("!HH", 0x0001, 0) + COOKIE + transaction
    server = socket.gethostbyname(STUN_HOST)
    sock.sendto(request, (server, STUN_PORT))
    deadline = time.monotonic() + 8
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
            if len(value) != size:
                break
            if attr == 0x0020 and size >= 8:
                family = value[1]
                port = struct.unpack("!H", value[2:4])[0] ^ (MAGIC >> 16)
                if family == 0x01:
                    ip_bytes = bytes(a ^ b for a, b in zip(value[4:8], COOKIE))
                    return socket.inet_ntop(socket.AF_INET, ip_bytes), port
            if attr == 0x0001 and size >= 8 and value[1] == 0x01:
                port = struct.unpack("!H", value[2:4])[0]
                return socket.inet_ntop(socket.AF_INET, value[4:8]), port
            pos += 4 + ((size + 3) & ~3)
    raise TimeoutError("STUN server did not return a mapped IPv4 endpoint")


def comment_payload(comment, key, session, worker):
    if comment.get("user", {}).get("login") != "github-actions[bot]":
        return None
    body = comment.get("body", "")
    marker = f"{RENDEZVOUS_MARKER}run={session} worker={worker} -->"
    start = body.find(marker)
    if start < 0:
        return None
    try:
        return unseal(body[start + len(marker):].strip(), key)
    except (ValueError, TypeError, json.JSONDecodeError):
        return None


def make_packet(key, session, source, destination, sequence, kind, ack_sequence=None):
    if kind not in ("probe", "ack"):
        raise ValueError("unsupported probe packet type")
    if kind == "probe":
        payload = hashlib.sha256(
            f"MatrixFlow direct UDP {session} {source} {sequence}".encode()
        ).digest() * 8
    else:
        payload = b""
    record = {
        "version": 2,
        "kind": kind,
        "session": session,
        "source": source,
        "destination": destination,
        "sequence": sequence,
        "ack_sequence": ack_sequence,
        "payload": base64.b64encode(payload).decode("ascii"),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }
    raw = json.dumps(record, sort_keys=True, separators=(",", ":")).encode("utf-8")
    record["hmac"] = hmac.new(key, raw, hashlib.sha256).hexdigest()
    return json.dumps(record, sort_keys=True, separators=(",", ":")).encode("utf-8")


def verify_packet(raw, key, session, expected_source, expected_destination):
    try:
        record = json.loads(raw)
        supplied = record.pop("hmac")
        canonical = json.dumps(record, sort_keys=True, separators=(",", ":")).encode("utf-8")
        expected_mac = hmac.new(key, canonical, hashlib.sha256).hexdigest()
        payload = base64.b64decode(record["payload"], validate=True)
        valid = (
            record.get("version") == 2
            and record.get("session") == session
            and record.get("source") == expected_source
            and record.get("destination") == expected_destination
            and record.get("kind") in ("probe", "ack")
            and hmac.compare_digest(str(supplied), expected_mac)
            and hashlib.sha256(payload).hexdigest() == record.get("sha256")
        )
        return valid, record
    except (ValueError, KeyError, TypeError, json.JSONDecodeError):
        return False, {}


def publish_state(root, token, comment_id, session, worker, state):
    marker = f"{RENDEZVOUS_MARKER}run={session} worker={worker} -->"
    body = marker + "\n" + seal(state, bytes.fromhex(os.environ["MF_RENDEZVOUS_KEY"]))
    if comment_id is None:
        created = api("POST", root + f"/issues/{ISSUE}/comments", token, {"body": body})
        return created["id"]
    api("PATCH", f"{root}/issues/comments/{comment_id}", token, {"body": body})
    return comment_id


def percentile(values, p):
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, int(round((len(ordered) - 1) * p))))
    return round(ordered[index], 3)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker-id", required=True, choices=sorted(PEERS))
    parser.add_argument("--duration-seconds", type=int, default=25)
    parser.add_argument("--require-direct", action="store_true")
    args = parser.parse_args()
    if not 5 <= args.duration_seconds <= 60:
        parser.error("--duration-seconds must be in 5..60")

    key = bytes.fromhex(os.environ["MF_RENDEZVOUS_KEY"])
    if len(key) != 32:
        raise ValueError("MF_RENDEZVOUS_KEY must contain 32 bytes of hex")
    token = os.environ["GITHUB_TOKEN"]
    repo = os.environ["GITHUB_REPOSITORY"]
    run_id = os.environ["GITHUB_RUN_ID"]
    run_attempt = os.environ.get("GITHUB_RUN_ATTEMPT", "1")
    session = f"{run_id}-{run_attempt}"
    worker = args.worker_id
    peer = (PEERS - {worker}).pop()
    root = f"{API}/repos/{repo}"
    comments_url = f"{root}/issues/{ISSUE}/comments?per_page=100&sort=updated&direction=desc"
    out = Path("direct-udp-output")
    out.mkdir(exist_ok=True)

    # Keep one UDP socket bound from STUN discovery through the punch attempt;
    # changing sockets can change the NAT mapping.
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
    state = {
        "version": 2, "session": session, "worker": worker, "utc": utc(),
        "endpoint": endpoint, "inventory": inventory, "phase": "candidate",
        "punch_at": None,
    }
    comment_id = None
    deadline = time.monotonic() + 60
    peer_state = None

    try:
        comment_id = publish_state(root, token, comment_id, session, worker, state)
        print(json.dumps({"event": "stun_candidate_published", "worker": worker}), flush=True)

        # Exchange candidates over the existing HTTPS control plane.
        while time.monotonic() < deadline:
            for comment in api("GET", comments_url, token):
                candidate = comment_payload(comment, key, session, peer)
                if candidate and candidate.get("session") == session and candidate.get("worker") == peer:
                    peer_state = candidate
                    break
            if peer_state:
                break
            time.sleep(1)
        if peer_state is None:
            raise TimeoutError("peer STUN candidate was not published")

        # worker-x64 coordinates a future simultaneous UDP opening over the
        # encrypted rendezvous; the ARM peer explicitly acknowledges the same
        # punch time before either side starts transmitting.
        if worker == "ubuntu-x64":
            punch_at = round(time.time() + 15, 3)
            state.update({"phase": "ready", "punch_at": punch_at})
            comment_id = publish_state(root, token, comment_id, session, worker, state)
            print(json.dumps({"event": "udp_punch_scheduled", "worker": worker,
                              "punch_at": punch_at}), flush=True)
            acknowledged = False
            while time.monotonic() < deadline:
                for comment in api("GET", comments_url, token):
                    candidate = comment_payload(comment, key, session, peer)
                    if (candidate and candidate.get("session") == session
                            and candidate.get("worker") == peer
                            and candidate.get("phase") == "ready"
                            and candidate.get("punch_at") == punch_at):
                        peer_state = candidate
                        acknowledged = True
                        break
                if acknowledged:
                    break
                time.sleep(1)
            if not acknowledged:
                raise TimeoutError("peer did not acknowledge synchronized UDP punch")
        else:
            punch_at = None
            acknowledged = False
            while time.monotonic() < deadline:
                for comment in api("GET", comments_url, token):
                    candidate = comment_payload(comment, key, session, peer)
                    if (candidate and candidate.get("session") == session
                            and candidate.get("worker") == peer
                            and candidate.get("phase") == "ready"
                            and isinstance(candidate.get("punch_at"), (int, float))):
                        peer_state = candidate
                        punch_at = float(candidate["punch_at"])
                        acknowledged = True
                        break
                if acknowledged:
                    break
                time.sleep(1)
            if not acknowledged:
                raise TimeoutError("no synchronized UDP punch time was published")
            state.update({"phase": "ready", "punch_at": punch_at})
            comment_id = publish_state(root, token, comment_id, session, worker, state)
            print(json.dumps({"event": "udp_punch_acknowledged", "worker": worker,
                              "punch_at": punch_at}), flush=True)

        peer_endpoint = (peer_state["endpoint"]["ip"], int(peer_state["endpoint"]["port"]))
        print(json.dumps({"event": "peer_stun_candidate", "worker": worker,
                          "peer": peer, "endpoint": list(peer_endpoint),
                          "scheduled_start": punch_at}), flush=True)
        wait = punch_at - time.time()
        if wait > 0:
            time.sleep(wait)

        sent_times = {}
        received_probes = set()
        received_acks = set()
        rtts_ms = []
        invalid_packets = 0
        sent = 0
        start = time.monotonic()
        duration_end = start + args.duration_seconds
        next_send = start
        sock.settimeout(0.025)

        # Both endpoints send probes at the same time to open their NAT
        # mappings. A valid probe is immediately acknowledged to its observed
        # source endpoint; this also tests the reverse direction.
        while time.monotonic() < duration_end:
            now = time.monotonic()
            if now >= next_send and sent < 100:
                sent += 1
                sent_times[sent] = now
                datagram = make_packet(key, session, worker, peer, sent, "probe")
                sock.sendto(datagram, peer_endpoint)
                next_send = now + 0.2
            try:
                raw, source = sock.recvfrom(2048)
                valid, record = verify_packet(raw, key, session, peer, worker)
                if not valid:
                    invalid_packets += 1
                    continue
                if record["kind"] == "probe":
                    sequence = int(record["sequence"])
                    received_probes.add(sequence)
                    ack = make_packet(
                        key, session, worker, peer, sequence, "ack",
                        ack_sequence=sequence,
                    )
                    sock.sendto(ack, source)
                elif record["kind"] == "ack":
                    sequence = int(record["ack_sequence"])
                    if sequence in sent_times and sequence not in received_acks:
                        received_acks.add(sequence)
                        rtts_ms.append((time.monotonic() - sent_times[sequence]) * 1000.0)
            except socket.timeout:
                pass

        consecutive_jitter = [
            abs(rtts_ms[i] - rtts_ms[i - 1]) for i in range(1, len(rtts_ms))
        ]
        summary = {
            "worker": worker, "peer": peer, "session": session,
            "stun_endpoint": endpoint, "peer_stun_endpoint": peer_endpoint,
            "sent_probes": sent, "received_peer_probes": len(received_probes),
            "received_acks": len(received_acks), "invalid_packets": invalid_packets,
            "probe_loss_percent": round(100.0 * (1 - len(received_acks) / sent), 2) if sent else 100.0,
            "rtt_ms_p50": percentile(rtts_ms, 0.50),
            "rtt_ms_p95": percentile(rtts_ms, 0.95),
            "jitter_ms_mean_abs": round(sum(consecutive_jitter) / len(consecutive_jitter), 3)
                if consecutive_jitter else None,
            "direct_udp_success": bool(received_probes and received_acks),
            "transport": "synchronized direct UDP probe after STUN candidate exchange",
            "rendezvous_used_for_datagrams": False,
            "duration_seconds": round(time.monotonic() - start, 2),
        }
        (out / f"{worker}-summary.json").write_text(json.dumps(summary, indent=2))
        print(json.dumps({"event": "direct_udp_summary", **summary}), flush=True)
        if args.require_direct and not summary["direct_udp_success"]:
            raise SystemExit("direct UDP path was not established")
    finally:
        sock.close()


if __name__ == "__main__":
    main()

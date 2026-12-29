#!/usr/bin/env python3
"""Coordinated direct-UDP NAT traversal probe for two hosted MatrixFlow workers.

Workers exchange ephemeral X25519 public keys through run-scoped GitHub issue
comments. They derive a pairwise key locally with HKDF-SHA256, seal the STUN
candidate records with AES-256-GCM, and coordinate a synchronized UDP punch.
Only synthetic probe/ack packets are sent over UDP. No application traffic is
forwarded and the established TLS relay remains the required fallback.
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
import tempfile
import time
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric.x25519 import (
    X25519PrivateKey, X25519PublicKey,
)
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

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


def public_key_b64(private_key):
    raw = private_key.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
    return base64.b64encode(raw).decode("ascii")


def derive_peer_key(private_key, peer_public_b64, session):
    """Derive a 256-bit pairwise key; no shared key is passed through Actions."""
    peer_raw = base64.b64decode(peer_public_b64, validate=True)
    peer_public = X25519PublicKey.from_public_bytes(peer_raw)
    shared_secret = private_key.exchange(peer_public)
    ordered_peers = ",".join(sorted(PEERS))
    salt = hashlib.sha256(
        f"MatrixFlow/{session}/{ordered_peers}".encode("utf-8")
    ).digest()
    return HKDF(
        algorithm=hashes.SHA256(),
        length=32,
        salt=salt,
        info=b"MatrixFlow/direct-udp/pairwise-key/v2",
    ).derive(shared_secret)


def seal(obj, key):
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
    try:
        plaintext = AESGCM(key).decrypt(raw[1:13], raw[13:], RENDEZVOUS_AAD)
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
            if attr == 0x0020 and size >= 8 and value[1] == 0x01:
                port = struct.unpack("!H", value[2:4])[0] ^ (MAGIC >> 16)
                ip_bytes = bytes(a ^ b for a, b in zip(value[4:8], COOKIE))
                return socket.inet_ntop(socket.AF_INET, ip_bytes), port
            if attr == 0x0001 and size >= 8 and value[1] == 0x01:
                port = struct.unpack("!H", value[2:4])[0]
                return socket.inet_ntop(socket.AF_INET, value[4:8]), port
            pos += 4 + ((size + 3) & ~3)
    raise TimeoutError("STUN server did not return a mapped IPv4 endpoint")


def announcement_payload(comment, session, worker):
    if comment.get("user", {}).get("login") != "github-actions[bot]":
        return None
    body = comment.get("body", "")
    marker = f"{RENDEZVOUS_MARKER}run={session} worker={worker} -->"
    start = body.find(marker)
    if start < 0:
        return None
    try:
        value = json.loads(body[start + len(marker):].strip())
    except (ValueError, TypeError, json.JSONDecodeError):
        return None
    if value.get("version") != 2 or value.get("session") != session or value.get("worker") != worker:
        return None
    if not isinstance(value.get("public_key"), str):
        return None
    return value


def publish_state(root, token, comment_id, session, worker, public_key, shared_key,
                  endpoint_state=None):
    announcement = {
        "version": 2,
        "session": session,
        "worker": worker,
        "public_key": public_key,
        "sealed_endpoint": seal(endpoint_state, shared_key)
            if endpoint_state is not None and shared_key is not None else None,
    }
    marker = f"{RENDEZVOUS_MARKER}run={session} worker={worker} -->"
    body = marker + "\n" + json.dumps(
        announcement, sort_keys=True, separators=(",", ":")
    )
    if comment_id is None:
        created = api("POST", root + f"/issues/{ISSUE}/comments", token, {"body": body})
        return created["id"]
    api("PATCH", f"{root}/issues/comments/{comment_id}", token, {"body": body})
    return comment_id


def is_active_worker_job(jobs, worker):
    expected = f"Direct UDP / {worker}"
    return any(
        item.get("name") == expected
        and item.get("status") == "in_progress"
        and item.get("conclusion") is None
        for item in jobs
    )


def percentile(values, p):
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, int(round((len(ordered) - 1) * p))))
    return round(ordered[index], 3)


def make_packet(key, session, source, destination, sequence, kind, ack_sequence=None):
    if kind not in ("probe", "ack"):
        raise ValueError("unsupported probe packet type")
    payload = hashlib.sha256(
        f"MatrixFlow direct UDP {session} {source} {sequence}".encode()
    ).digest() * 8 if kind == "probe" else b""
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
    canonical = json.dumps(record, sort_keys=True, separators=(",", ":")).encode("utf-8")
    record["hmac"] = hmac.new(key, canonical, hashlib.sha256).hexdigest()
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker-id", required=True, choices=sorted(PEERS))
    parser.add_argument("--duration-seconds", type=int, default=25)
    parser.add_argument("--require-direct", action="store_true")
    args = parser.parse_args()
    if not 5 <= args.duration_seconds <= 60:
        parser.error("--duration-seconds must be in 5..60")

    token = os.environ["GITHUB_TOKEN"]
    repo = os.environ["GITHUB_REPOSITORY"]
    run_id = os.environ["GITHUB_RUN_ID"]
    run_attempt = os.environ.get("GITHUB_RUN_ATTEMPT", "1")
    session = f"{run_id}-{run_attempt}"
    worker = args.worker_id
    peer = (PEERS - {worker}).pop()
    root = f"{API}/repos/{repo}"
    # Issue 526 has a long history. Filter by this workflow run's creation
    # time instead of taking page one of old comments.
    run_meta = api("GET", f"{root}/actions/runs/{run_id}", token)
    if (str(run_meta.get("id")) != str(run_id)
            or (run_meta.get("repository") or {}).get("full_name") != repo):
        raise PermissionError("current GitHub token could not verify this Actions run")
    if str(run_meta.get("run_attempt", run_attempt)) != str(run_attempt):
        raise PermissionError("Actions run attempt does not match this worker")
    if run_meta.get("head_sha") != os.environ.get("GITHUB_SHA"):
        raise PermissionError("Actions run commit does not match this worker checkout")
    jobs_url = f"{root}/actions/runs/{run_id}/jobs?per_page=100"
    own_jobs = api("GET", jobs_url, token).get("jobs", [])
    if not is_active_worker_job(own_jobs, worker):
        raise PermissionError("current worker is not an active job in this Actions run")
    created_at = run_meta.get("created_at")
    if not created_at:
        raise RuntimeError("Actions run response omitted created_at")
    run_started = datetime.fromisoformat(
        created_at.replace("Z", "+00:00")
    ) - timedelta(minutes=2)
    since = run_started.isoformat(timespec="seconds").replace("+00:00", "Z")
    query = urllib.parse.urlencode({"per_page": 100, "since": since})
    comments_url = f"{root}/issues/{ISSUE}/comments?{query}"
    out = Path("direct-udp-output")
    out.mkdir(exist_ok=True)

    # One socket stays bound from STUN discovery through the NAT punch.
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("0.0.0.0", 0))
    private_key = X25519PrivateKey.generate()
    own_public_b64 = public_key_b64(private_key)
    mapped_ip, mapped_port = stun_discover(sock)
    inventory = {
        "worker": worker, "session": session, "utc": utc(),
        "os": platform.platform(), "machine": platform.machine(),
        "logical_cpus": os.cpu_count(), "stun_server": f"{STUN_HOST}:{STUN_PORT}",
        "candidate_family": "IPv4",
    }
    (out / f"{worker}-inventory.json").write_text(json.dumps(inventory, indent=2))
    comment_id = None
    deadline = time.monotonic() + 180

    try:
        # Publish only the ephemeral public key. No shared secret or public
        # endpoint is placed in a job output, log, or plaintext issue comment.
        comment_id = publish_state(
            root, token, comment_id, session, worker, own_public_b64, None, None
        )
        print(json.dumps({"event": "ephemeral_peer_key_published", "worker": worker}), flush=True)

        peer_announcement = None
        while time.monotonic() < deadline:
            for comment in api("GET", comments_url, token):
                candidate = announcement_payload(comment, session, peer)
                if candidate:
                    peer_jobs = api("GET", jobs_url, token).get("jobs", [])
                    if is_active_worker_job(peer_jobs, peer):
                        peer_announcement = candidate
                        break
            if peer_announcement:
                break
            time.sleep(1)
        if peer_announcement is None:
            raise TimeoutError("peer ephemeral public key was not published")

        shared_key = derive_peer_key(private_key, peer_announcement["public_key"], session)
        quic_temp = None
        quic_identity = None
        if worker == "ubuntu-arm64":
            from direct_quic_transport import create_server_identity
            quic_temp = tempfile.TemporaryDirectory(prefix="matrixflow-quic-")
            quic_identity = create_server_identity(worker, quic_temp.name)
        endpoint_state = {
            "version": 2, "session": session, "worker": worker,
            "endpoint": {"ip": mapped_ip, "port": mapped_port},
            "inventory": inventory, "phase": "candidate", "punch_at": None,
        }
        if quic_identity is not None:
            # The certificate authority is public, but its integrity and
            # association with this peer are protected by pairwise AES-GCM.
            endpoint_state["quic_server_name"] = worker
            endpoint_state["quic_ca_pem"] = quic_identity["ca_pem"]
        comment_id = publish_state(
            root, token, comment_id, session, worker,
            own_public_b64, shared_key, endpoint_state,
        )

        def read_peer_state():
            for item in api("GET", comments_url, token):
                candidate = announcement_payload(item, session, peer)
                if not candidate or not candidate.get("sealed_endpoint"):
                    continue
                try:
                    state = unseal(candidate["sealed_endpoint"], shared_key)
                except (ValueError, TypeError):
                    continue
                if state.get("session") == session and state.get("worker") == peer:
                    return state
            return None

        # The x64 peer proposes a future punch instant; ARM acknowledges that
        # exact instant over the encrypted rendezvous before probes begin.
        peer_state = None
        if worker == "ubuntu-x64":
            peer_state = None
            while time.monotonic() < deadline and peer_state is None:
                peer_state = read_peer_state()
                if peer_state is None:
                    time.sleep(1)
            if peer_state is None:
                raise TimeoutError("peer encrypted UDP candidate was not published")
            punch_at = round(time.time() + 20, 3)
            endpoint_state.update({"phase": "ready", "punch_at": punch_at})
            comment_id = publish_state(
                root, token, comment_id, session, worker,
                own_public_b64, shared_key, endpoint_state,
            )
            print(json.dumps({"event": "udp_punch_scheduled", "worker": worker,
                              "punch_at": punch_at}), flush=True)
            acknowledged = False
            while time.monotonic() < deadline:
                peer_state = read_peer_state()
                if (peer_state and peer_state.get("phase") == "ready"
                        and peer_state.get("punch_at") == punch_at):
                    acknowledged = True
                    break
                time.sleep(1)
            if not acknowledged:
                raise TimeoutError("peer did not acknowledge synchronized UDP punch")
        else:
            peer_state = None
            while time.monotonic() < deadline and peer_state is None:
                peer_state = read_peer_state()
                if peer_state is None or peer_state.get("phase") != "ready":
                    peer_state = None
                    time.sleep(1)
            if peer_state is None:
                raise TimeoutError("controller did not schedule synchronized UDP punch")
            punch_at = float(peer_state["punch_at"])
            endpoint_state.update({"phase": "ready", "punch_at": punch_at})
            comment_id = publish_state(
                root, token, comment_id, session, worker,
                own_public_b64, shared_key, endpoint_state,
            )
            print(json.dumps({"event": "udp_punch_acknowledged", "worker": worker,
                              "punch_at": punch_at}), flush=True)

        peer_endpoint = (
            peer_state["endpoint"]["ip"], int(peer_state["endpoint"]["port"])
        )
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

        # Both endpoints send simultaneously to open their outbound NAT
        # mappings. A valid probe is acknowledged to the observed source tuple.
        while time.monotonic() < duration_end:
            now = time.monotonic()
            if now >= next_send and sent < 100:
                sent += 1
                sent_times[sent] = now
                sock.sendto(
                    make_packet(key=shared_key, session=session, source=worker,
                                destination=peer, sequence=sent, kind="probe"),
                    peer_endpoint,
                )
                next_send = now + 0.2
            try:
                raw, source = sock.recvfrom(2048)
                valid, record = verify_packet(raw, shared_key, session, peer, worker)
                if not valid:
                    invalid_packets += 1
                    continue
                if record["kind"] == "probe":
                    sequence = int(record["sequence"])
                    received_probes.add(sequence)
                    ack = make_packet(
                        shared_key, session, worker, peer, sequence, "ack",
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

        jitter = [abs(rtts_ms[i] - rtts_ms[i - 1]) for i in range(1, len(rtts_ms))]
        summary = {
            "worker": worker, "peer": peer, "session": session,
            "candidate_family": "IPv4", "stun_server": STUN_HOST,
            "sent_probes": sent, "received_peer_probes": len(received_probes),
            "received_acks": len(received_acks), "invalid_packets": invalid_packets,
            "probe_loss_percent": round(100.0 * (1 - len(received_acks) / sent), 2)
                if sent else 100.0,
            "rtt_ms_p50": percentile(rtts_ms, 0.50),
            "rtt_ms_p95": percentile(rtts_ms, 0.95),
            "jitter_ms_mean_abs": round(sum(jitter) / len(jitter), 3) if jitter else None,
            "direct_udp_success": bool(received_probes and received_acks),
            "transport": "synchronized direct UDP probe after X25519/AES-GCM rendezvous",
            "rendezvous_used_for_datagrams": False,
            "endpoint_disclosed_to_public_logs": False,
            "duration_seconds": round(time.monotonic() - start, 2),
        }
        (out / f"{worker}-summary.json").write_text(json.dumps(summary, indent=2))
        print(json.dumps({"event": "direct_udp_summary", **summary}), flush=True)
        if args.require_direct and not summary["direct_udp_success"]:
            raise SystemExit("direct UDP path was not established")

        if summary["direct_udp_success"]:
            from direct_quic_transport import run_quic_transport
            if worker == "ubuntu-arm64":
                quic_result = run_quic_transport(
                    sock,
                    role="server",
                    session=session,
                    auth_key=shared_key,
                    server_name=worker,
                    certfile=quic_identity["certfile"],
                    keyfile=quic_identity["keyfile"],
                )
            else:
                ca_pem = peer_state.get("quic_ca_pem")
                if not isinstance(ca_pem, str) or peer_state.get("quic_server_name") != peer:
                    raise PermissionError("peer rendezvous omitted its pinned QUIC trust anchor")
                quic_result = run_quic_transport(
                    sock,
                    role="client",
                    session=session,
                    auth_key=shared_key,
                    peer_endpoint=peer_endpoint,
                    server_name=peer,
                    ca_pem=ca_pem,
                )
            summary["quic"] = quic_result
            (out / f"{worker}-summary.json").write_text(
                json.dumps(summary, indent=2, sort_keys=True)
            )
            print(json.dumps({
                "event": "direct_quic_summary",
                "worker": worker,
                **quic_result,
            }), flush=True)
    finally:
        sock.close()
        if "quic_temp" in locals() and quic_temp is not None:
            quic_temp.cleanup()


if __name__ == "__main__":
    main()

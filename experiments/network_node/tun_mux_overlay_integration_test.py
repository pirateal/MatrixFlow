#!/usr/bin/env python3
"""Four-client local WebSocket/MuxTunnel/IP-router integration test."""
import hashlib
import ipaddress
import os
import socket
import struct
import subprocess
import tempfile
import threading
import sys
from pathlib import Path

from tcp_mux import MuxTunnel
from secure_tls_stream import TLSByteStream, certificate_sha256
from reverse_tcp_bridge import connect_websocket, recv_frame, send_frame, token_proof
from tun_mux_overlay import (
    MTU, NODE_IPS, OverlayController, recv_ip_packet, send_ip_packet
)


def ipv4_packet(source, destination, payload):
    total = 20 + len(payload)
    header = struct.pack(
        "!BBHHHBBH4s4s",
        0x45, 0, total, 0x4455, 0, 64, 6, 0,
        ipaddress.IPv4Address(source).packed,
        ipaddress.IPv4Address(destination).packed,
    )
    return header + payload


def connect_worker(url, repo, run_id, node_id, tls_fingerprint):
    fake_token = "local-test-token-" + node_id + "-" + ("z" * 40)
    raw_ws = connect_websocket(url, timeout=10)
    ws = TLSByteStream(raw_ws, expected_fingerprint=tls_fingerprint)
    challenge = recv_frame(ws)
    nonce = challenge.get("nonce")
    generation = challenge.get("generation")
    epoch = challenge.get("epoch")
    if (challenge.get("type") != "challenge" or not isinstance(nonce, str) or
            type(generation) is not int or not isinstance(epoch, str)):
        raise AssertionError("controller challenge is missing generation identity")
    send_frame(ws, {
        "type": "hello", "node_id": node_id,
        "repo": repo, "run_id": run_id,
        "generation": generation, "epoch": epoch,
        "github_token": fake_token,
        "proof": token_proof(fake_token, nonce, node_id, run_id),
    })
    # Authentication is asynchronous: the controller first acknowledges
    # receipt, then validates the GitHub token before sending the welcome.
    # Do not mistake the valid intermediate frame for a completed handshake.
    for _ in range(32):
        welcome = recv_frame(ws)
        if welcome == {"type": "welcome", "worker": node_id}:
            break
        if welcome != {"type": "auth_pending"}:
            raise AssertionError("unexpected controller handshake frame: %r" % (welcome,))
    else:
        raise AssertionError("controller did not send welcome after auth_pending")
    fabric_ready = threading.Event()

    def worker_stream_open(metadata):
        if metadata == {
            "kind": "fabric_ready",
            "node_id": node_id,
            "generation": generation,
            "epoch": epoch,
        }:
            fabric_ready.set()
            mux_end, closed_end = socket.socketpair()
            closed_end.close()
            return mux_end
        raise PermissionError("unexpected controller control OPEN")

    mux = MuxTunnel(ws, on_open=worker_stream_open, stream_id_start=2)
    stream = mux.open_stream({
        "kind": "tun_link", "node_id": node_id,
        "virtual_ip": NODE_IPS[node_id], "mtu": MTU,
    }, timeout=10)
    stream.settimeout(10)
    return mux, stream, fabric_ready


def main():
    # MuxTunnel uses short-lived daemon readers. Route their diagnostic prints
    # to unbuffered stderr so shutdown cannot abort while stdout is finalizing.
    sys.stdout = sys.stderr
    repo = "local/matrixflow-overlay-test"
    run_id = "overlay-session-test-01"
    tls_temp = tempfile.TemporaryDirectory()
    cert = Path(tls_temp.name) / "controller.crt"
    key = Path(tls_temp.name) / "controller.key"
    subprocess.run([
        "openssl", "req", "-x509", "-newkey", "rsa:2048", "-sha256",
        "-nodes", "-days", "1", "-keyout", str(key), "-out", str(cert),
        "-subj", "/CN=matrixflow-overlay-integration-test",
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    os.chmod(key, 0o600)
    tls_fingerprint = certificate_sha256(cert)
    controller = OverlayController(
        repo, run_id, "local", "local-sha",
        certfile=str(cert), keyfile=str(key),
        auth_validator=lambda *args: None, port=0
    )
    port = controller.start()
    url = f"ws://127.0.0.1:{port}/mfrpc"
    sessions = {}
    errors = []
    lock = threading.Lock()

    def worker(node_id):
        try:
            mux, stream, fabric_ready = connect_worker(
                url, repo, run_id, node_id, tls_fingerprint
            )
            with lock:
                sessions[node_id] = (mux, stream, fabric_ready)
        except Exception as exc:
            with lock:
                errors.append((node_id, repr(exc)))

    threads = [
        threading.Thread(target=worker, args=(node_id,), daemon=True)
        for node_id in sorted(NODE_IPS)
    ]
    try:
        for thread in threads:
            thread.start()
        if not controller.ready.wait(10):
            raise AssertionError("controller session barrier did not release four workers")
        # Let each client finish its OPEN/OK handshake before waiting on
        # the router barrier. Checking links_ready first masks useful client
        # handshake errors and can fail at the same instant as open_stream's
        # timeout.
        for thread in threads:
            thread.join(15)
        if any(thread.is_alive() for thread in threads):
            raise AssertionError("worker OPEN handshakes did not finish")
        if errors:
            raise AssertionError("worker connection errors: %r" % (errors,))
        if set(sessions) != set(NODE_IPS):
            raise AssertionError("not all workers opened a TUN stream")
        if not controller.router.links_ready.wait(10):
            registered = sorted(controller.router.links)
            raise AssertionError(
                "four multiplexed TUN links were not registered; got %r" % registered
            )

        # The controller must explicitly release the worker-side probe gate
        # only after every link is installed in the router.
        for node_id in sorted(NODE_IPS):
            control = controller.muxes[node_id].open_stream({
                "kind": "fabric_ready",
                "node_id": node_id,
                "generation": controller.generation_fence.snapshot().generation,
                "epoch": controller.generation_fence.snapshot().epoch,
            }, timeout=10)
            control.close()
        for node_id, (_mux, _stream, ready) in sessions.items():
            if not ready.wait(3):
                raise AssertionError("controller fabric-ready barrier was not delivered to %s" % node_id)

        ring = [
            ("worker-01", "worker-02"),
            ("worker-02", "worker-03"),
            ("worker-03", "worker-04"),
            ("worker-04", "worker-01"),
        ]
        forward = {}
        for source, target in ring:
            payload = (f"MatrixFlow packet {source} -> {target}:".encode()
                       + bytes(range(256)) * 4)
            packet = ipv4_packet(NODE_IPS[source], NODE_IPS[target], payload)
            forward[(source, target)] = packet
            send_ip_packet(sessions[source][1], packet)

        for source, target in ring:
            received = recv_ip_packet(sessions[target][1])
            expected = forward[(source, target)]
            if received != expected:
                raise AssertionError("forward packet mismatch %s -> %s" % (source, target))

        reverse = {}
        for source, target in ring:
            payload = (f"MatrixFlow reverse {target} -> {source}:".encode()
                       + bytes(reversed(range(256))) * 4)
            packet = ipv4_packet(NODE_IPS[target], NODE_IPS[source], payload)
            reverse[(target, source)] = packet
            send_ip_packet(sessions[target][1], packet)

        for source, target in ring:
            received = recv_ip_packet(sessions[source][1])
            expected = reverse[(target, source)]
            if received != expected:
                raise AssertionError("reverse packet mismatch %s -> %s" % (target, source))

        stats = controller.router.stats()
        if stats["total_packets"] != 8:
            raise AssertionError("expected 8 routed packets, got %d" % stats["total_packets"])
        digest = hashlib.sha256(
            b"".join(forward[key] + reverse[(key[1], key[0])] for key in ring)
        ).hexdigest()
        print("FOUR_CLIENT_MUX_IPV4_OVERLAY_LOCAL_PASS", {
            "workers": len(sessions), "directed_packets": stats["total_packets"],
            "bytes": stats["total_bytes"], "sha256": digest,
        })
    finally:
        controller.close()
        for mux, stream, _ready in sessions.values():
            try:
                stream.close()
            except OSError:
                pass
            mux.close()
        for thread in threads:
            thread.join(2)
        tls_temp.cleanup()


if __name__ == "__main__":
    main()

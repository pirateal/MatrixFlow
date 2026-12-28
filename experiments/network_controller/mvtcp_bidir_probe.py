#!/usr/bin/env python3
"""Small bidirectional TCP/UDP integrity and latency probe for the MVTCP TUN."""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import socket
import statistics
import struct
import threading
import time
from pathlib import Path

TCP_PORT = 23103
UDP_PORT = 23104
STREAMS = 4
TCP_PAYLOAD_BYTES = 64 * 1024
UDP_PACKETS = 16
UDP_PACKET_BYTES = 1024
SERVER_TIMEOUT = 180


def tcp_payload(flow: int) -> bytes:
    return bytes(((index * 17 + flow * 31) & 0xFF) for index in range(TCP_PAYLOAD_BYTES))


def recv_all(sock: socket.socket) -> bytes:
    parts = []
    while True:
        chunk = sock.recv(8192)
        if not chunk:
            return b"".join(parts)
        parts.append(chunk)


def serve_tcp(listener: socket.socket) -> dict:
    listener.settimeout(SERVER_TIMEOUT)
    accepted = []
    for _ in range(STREAMS):
        conn, address = listener.accept()
        conn.settimeout(SERVER_TIMEOUT)
        accepted.append((conn, address))

    def handle(item):
        conn, address = item
        with conn:
            received = recv_all(conn)
            # Each client flow carries its flow index in the first byte.
            flow = received[0] // 31 if received else -1
            # The client sends the flow index separately in a 4-byte prefix.
            if len(received) < 4:
                raise RuntimeError("TCP flow shorter than flow header")
            flow = struct.unpack("!I", received[:4])[0]
            payload = received[4:]
            expected = tcp_payload(flow)
            if payload != expected:
                raise RuntimeError(f"TCP flow {flow} payload mismatch: {len(payload)} bytes")
            digest = hashlib.sha256(payload).hexdigest()
            conn.sendall(struct.pack("!I", flow) + payload)
            conn.shutdown(socket.SHUT_WR)
            return {"flow": flow, "bytes": len(payload), "sha256": digest, "peer": str(address)}

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=STREAMS) as pool:
            results = list(pool.map(handle, accepted))
        if sorted(item["flow"] for item in results) != list(range(STREAMS)):
            raise RuntimeError("TCP flow IDs were missing or duplicated")
        print("MFCOMM_TCP_SERVER_PASS streams=4 request_bytes=262144 response_bytes=262144", flush=True)
        return {"streams": results}
    finally:
        listener.close()
        for conn, _ in accepted:
            try:
                conn.close()
            except OSError:
                pass


def serve_udp(sock: socket.socket) -> dict:
    sock.settimeout(SERVER_TIMEOUT)
    replies = []
    for _ in range(UDP_PACKETS):
        data, address = sock.recvfrom(UDP_PACKET_BYTES + 64)
        if len(data) != UDP_PACKET_BYTES:
            raise RuntimeError(f"UDP datagram length mismatch: {len(data)}")
        sequence = struct.unpack("!I", data[:4])[0]
        expected_body = bytes(((sequence + index * 7) & 0xFF) for index in range(UDP_PACKET_BYTES - 4))
        if sequence >= UDP_PACKETS or data[4:] != expected_body:
            raise RuntimeError(f"UDP packet content mismatch: sequence={sequence}")
        sock.sendto(data, address)
        replies.append(sequence)
    sock.close()
    if sorted(replies) != list(range(UDP_PACKETS)):
        raise RuntimeError("UDP packets were lost or duplicated")
    print(f"MFCOMM_UDP_SERVER_PASS packets={len(replies)} bytes={len(replies) * UDP_PACKET_BYTES}", flush=True)
    return {"packets": len(replies), "bytes": len(replies) * UDP_PACKET_BYTES}


def server(bind_ip: str, ready_file: str) -> None:
    tcp = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    tcp.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    tcp.bind((bind_ip, TCP_PORT))
    tcp.listen(STREAMS)
    udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    udp.bind((bind_ip, UDP_PORT))
    Path(ready_file).write_text("ready", encoding="utf-8")
    print(f"MFCOMM_SERVER_READY bind={bind_ip} tcp={TCP_PORT} udp={UDP_PORT}", flush=True)
    results = {}
    errors = []

    def run_tcp():
        try:
            results["tcp"] = serve_tcp(tcp)
        except Exception as exc:
            errors.append(f"TCP server: {exc}")

    def run_udp():
        try:
            results["udp"] = serve_udp(udp)
        except Exception as exc:
            errors.append(f"UDP server: {exc}")

    threads = [threading.Thread(target=run_tcp, daemon=True), threading.Thread(target=run_udp, daemon=True)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(SERVER_TIMEOUT + 10)
    if any(thread.is_alive() for thread in threads):
        raise RuntimeError("server probe timed out")
    if errors:
        raise RuntimeError("; ".join(errors))
    print("MFCOMM_SERVER_PASS", flush=True)


def client(local_ip: str, peer_ip: str, output: str) -> dict:
    udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    udp.bind((local_ip, 0))
    udp.settimeout(15)
    udp_rtts = []
    for sequence in range(UDP_PACKETS):
        body = bytes(((sequence + index * 7) & 0xFF) for index in range(UDP_PACKET_BYTES - 4))
        packet = struct.pack("!I", sequence) + body
        started = time.perf_counter()
        udp.sendto(packet, (peer_ip, UDP_PORT))
        reply, _ = udp.recvfrom(UDP_PACKET_BYTES + 64)
        elapsed_ms = (time.perf_counter() - started) * 1000
        if reply != packet:
            raise RuntimeError(f"UDP echo mismatch sequence={sequence}")
        udp_rtts.append(elapsed_ms)
    udp.close()

    def one_tcp_flow(flow: int):
        payload = tcp_payload(flow)
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(90)
        sock.bind((local_ip, 0))
        started = time.perf_counter()
        try:
            sock.connect((peer_ip, TCP_PORT))
            sock.sendall(struct.pack("!I", flow) + payload)
            sock.shutdown(socket.SHUT_WR)
            reply = recv_all(sock)
        finally:
            sock.close()
        expected = struct.pack("!I", flow) + payload
        if reply != expected:
            raise RuntimeError(f"TCP echo mismatch flow={flow} received={len(reply)}")
        return {"flow": flow, "bytes_each_direction": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}

    tcp_started = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=STREAMS) as pool:
        tcp_results = list(pool.map(one_tcp_flow, range(STREAMS)))
    tcp_elapsed = max(time.perf_counter() - tcp_started, 1e-9)
    total_bidirectional = STREAMS * TCP_PAYLOAD_BYTES * 2
    tcp_mib_s = total_bidirectional / (1024 * 1024) / tcp_elapsed
    sorted_rtts = sorted(udp_rtts)
    report = {
        "local_ip": local_ip,
        "peer_ip": peer_ip,
        "udp": {
            "packets_each_direction": UDP_PACKETS,
            "bytes_each_direction": UDP_PACKETS * UDP_PACKET_BYTES,
            "rtt_median_ms": round(statistics.median(udp_rtts), 3),
            "rtt_p95_ms": round(sorted_rtts[int((len(sorted_rtts) - 1) * 0.95)], 3),
            "rtt_min_ms": round(min(udp_rtts), 3),
            "rtt_max_ms": round(max(udp_rtts), 3),
        },
        "tcp": {
            "streams": STREAMS,
            "bytes_each_direction": STREAMS * TCP_PAYLOAD_BYTES,
            "total_bidirectional_bytes": total_bidirectional,
            "elapsed_seconds": round(tcp_elapsed, 3),
            "bidirectional_mib_per_second": round(tcp_mib_s, 4),
            "sha256_verified_streams": len(tcp_results),
            "flows": tcp_results,
        },
    }
    Path(output).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("MFCOMM_UDP_CLIENT_PASS packets=16 bytes_each_direction=16384", flush=True)
    print(
        f"MFCOMM_TCP_CLIENT_PASS streams={STREAMS} bytes_each_direction={STREAMS * TCP_PAYLOAD_BYTES} "
        f"elapsed_seconds={tcp_elapsed:.3f} bidirectional_mib_per_second={tcp_mib_s:.4f} "
        f"sha256_verified={len(tcp_results)}",
        flush=True,
    )
    print("MFCOMM_BIDIRECTIONAL_PROBE_PASS", flush=True)
    print(json.dumps(report, indent=2), flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--role", choices=("server", "client"), required=True)
    parser.add_argument("--bind", default="10.240.0.2")
    parser.add_argument("--local", default="10.240.0.1")
    parser.add_argument("--peer", default="10.240.0.2")
    parser.add_argument("--ready-file", default="/tmp/mf-comm-server-ready")
    parser.add_argument("--output", default="mvtcp-communication-report.json")
    args = parser.parse_args()
    if args.role == "server":
        server(args.bind, args.ready_file)
    else:
        client(args.local, args.peer, args.output)


if __name__ == "__main__":
    main()

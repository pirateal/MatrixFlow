#!/usr/bin/env python3
"""Local UDP loopback benchmark for the MatrixFlow cache-NIC packet format."""
import argparse
import json
import socket
import statistics
import threading
import time

MAGIC = b"MFN1"
HEADER = 16
PAYLOAD = 16
PACKET = 64
MASK = 0x0F
STOP = threading.Event()


def transform(v):
    return (v * v + 3 * v + 5) & MASK


def make_packet(seq):
    head = MAGIC + seq.to_bytes(4, "big") + b"\x00" * 8
    payload = bytes((seq * 13 + i * 7 + (seq >> 3)) & MASK for i in range(PAYLOAD))
    body = head + payload
    return body + b"\x00" * (PACKET - len(body))


def process_packet(data):
    if len(data) != PACKET or data[:4] != MAGIC:
        return None
    seq = int.from_bytes(data[4:8], "big")
    p = bytes(transform(x) for x in data[HEADER:HEADER + PAYLOAD])
    body = data[:HEADER] + p
    return body + b"\x00" * (PACKET - len(body))


def echo_server(sock, stats):
    sock.settimeout(0.1)
    while not STOP.is_set():
        try:
            data, addr = sock.recvfrom(2048)
        except socket.timeout:
            continue
        except OSError:
            break
        response = process_packet(data)
        if response is None:
            stats["bad"] += 1
            continue
        try:
            sock.sendto(response, addr)
            stats["echoed"] += 1
        except OSError:
            stats["send_errors"] += 1


def percentile(values, p):
    if not values:
        return None
    vals = sorted(values)
    return vals[min(len(vals)-1, int((len(vals)-1)*p))] * 1e6


def run_batch(sock, target, count, batch_size, latencies):
    sent = 0
    received = 0
    start = time.perf_counter()
    while received < count:
        window = min(batch_size, count - sent)
        timestamps = {}
        for _ in range(window):
            seq = sent
            packet = make_packet(seq)
            timestamps[seq] = time.perf_counter_ns()
            sock.sendto(packet, target)
            sent += 1
        pending = set(timestamps)
        while pending:
            data, _ = sock.recvfrom(2048)
            now = time.perf_counter_ns()
            if len(data) != PACKET or data[:4] != MAGIC:
                raise RuntimeError("invalid response frame")
            seq = int.from_bytes(data[4:8], "big")
            if seq not in pending:
                raise RuntimeError(f"unexpected or duplicate sequence {seq}")
            expected = process_packet(make_packet(seq))
            if data != expected:
                raise RuntimeError(f"payload mismatch at sequence {seq}")
            latencies.append((now - timestamps[seq]) / 1e9)
            pending.remove(seq)
            received += 1
    elapsed = time.perf_counter() - start
    return elapsed, sent, received


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--packets", type=int, default=2000)
    args = ap.parse_args()
    if args.packets < 64:
        raise SystemExit("--packets must be at least 64")

    server = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    client = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 * 1024 * 1024)
    client.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 * 1024 * 1024)
    client.settimeout(2.0)
    server.bind(("127.0.0.1", 0))
    target = server.getsockname()
    stats = {"echoed": 0, "bad": 0, "send_errors": 0}
    thread = threading.Thread(target=echo_server, args=(server, stats), daemon=True)
    thread.start()

    results = []
    try:
        for batch in (1, 8, 16, 32, 64):
            latencies = []
            elapsed, sent, received = run_batch(client, target, args.packets, batch, latencies)
            results.append({
                "batch_size": batch,
                "packets": received,
                "elapsed_seconds": elapsed,
                "packets_per_second": received / elapsed,
                "latency_us_median": statistics.median(latencies) * 1e6,
                "latency_us_p95": percentile(latencies, 0.95),
                "latency_us_p99": percentile(latencies, 0.99),
                "sent": sent,
                "received": received,
                "loss": sent - received,
            })
    finally:
        STOP.set()
        thread.join(timeout=1)
        server.close()
        client.close()

    report = {
        "test": "matrixflow_udp_loopback",
        "packet_bytes": PACKET,
        "payload_symbols": PAYLOAD,
        "transform": "(x*x + 3*x + 5) mod 16",
        "endpoint": "127.0.0.1",
        "server_stats": stats,
        "results": results,
    }
    print("MATRIXFLOW_UDP_LOOPBACK_REPORT " + json.dumps(report, sort_keys=True))
    if stats["bad"] or stats["send_errors"] or any(x["loss"] for x in results):
        raise SystemExit("UDP_LOOPBACK_FAIL")
    print("MATRIXFLOW_UDP_LOOPBACK_PASS")
if __name__ == "__main__":
    main()

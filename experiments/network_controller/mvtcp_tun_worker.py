#!/usr/bin/env python3
"""One endpoint of a cross-runner MatrixFlow virtual-IP relay test."""
from __future__ import annotations

import argparse
import heapq
import ipaddress
import os
import queue
from pathlib import Path
import select
import socket
import subprocess
import threading
import time
import uuid

from agent import NetworkAgent
from ip_packet import (Packet, decode_packet, encode_packet,
                       decode_packet_batch, encode_packet_batch)
from tun_adapter import LinuxTun
from mvtcp_egress import RestrictedEgressGateway, egress_packet_allowed

CONTENT_TYPE = "application/vnd.matrixflow.mvt1-batch"
# Larger batches amortize authenticated HTTPS request/response overhead.
# Keep the envelope below MFC1's 256 KiB configured payload ceiling.
MAX_BATCH_PACKETS = 128
MAX_BATCH_BYTES = 240 * 1024
BATCH_FLUSH_SECONDS = 0.002
PORT_A = 23101
PORT_B = 23102


def parse_ip(raw):
    if len(raw) < 20 or raw[0] >> 4 != 4:
        return None
    ihl = (raw[0] & 15) * 4
    if ihl < 20 or len(raw) < ihl:
        raise RuntimeError("invalid IPv4 packet header")
    return ipaddress.ip_address(raw[12:16]), ipaddress.ip_address(raw[16:20]), raw[9], raw[8]


class Endpoint:
    def __init__(self, args, tun, sender, receiver):
        self.args = args
        self.tun = tun
        self.sender = sender
        self.receiver = receiver
        self.local = ipaddress.ip_address(args.local_ip)
        self.peer = ipaddress.ip_address(args.peer_ip)
        self.egress_ip = ipaddress.ip_address(args.egress_ip) if getattr(args, 'egress_ip', None) else None
        self.egress_port = int(getattr(args, 'egress_port', 443))
        self.egress_tun_packets = 0
        self.egress_relay_packets = 0
        self.stop = threading.Event()
        self.errors = []
        self.acks = 0
        self.tx_packets = 0
        self.tx_queue = queue.Queue(maxsize=2048)
        self.tcp_payload_tx = threading.Event()
        self.tcp_fin_tx = threading.Event()
        self.tcp_payload_bytes = 0
        self.tcp_fin_packets = 0
        self.tcp_delay_packets = 0
        self.tcp_delay_delivered = 0
        self.tcp_delay_total_ms = 0
        self.delay_condition = threading.Condition()
        self.delay_stop = threading.Event()
        self.delay_heap = []
        self.delay_order = 0
        self.delay_tx = (
            threading.Thread(target=self.drain_delayed_packets, daemon=True)
            if args.tcp_delay_ms or args.tcp_jitter_ms else None
        )
        self.drop_first_tcp_data = args.drop_first_tcp_data
        self.dropped_tcp_sequence = None
        self.retransmitted_dropped_tcp_sequence = False
        self.reorder_first_two_tcp_data = args.reorder_first_two_tcp_data
        self.held_tcp_packet = None
        self.held_tcp_sequence = None
        self.held_tcp_flow = None
        self.reordered_tcp_packets = False
        self.tx = threading.Thread(target=self.read_tun, daemon=True)
        self.batch_tx = threading.Thread(target=self.send_batches, daemon=True)
        self.rx = threading.Thread(target=self.read_relay, daemon=True)

    def packet_allowed(self, direction, source, destination, protocol, raw_packet):
        if self.args.transport != "egress":
            if direction == "tun":
                return source == self.local and destination == self.peer
            return source == self.peer and destination == self.local
        return egress_packet_allowed(
            role=self.args.role,
            direction=direction,
            source=source,
            destination=destination,
            protocol=protocol,
            raw_packet=raw_packet,
            local_ip=self.local,
            peer_ip=self.peer,
            egress_ip=self.egress_ip,
            egress_port=self.egress_port,
        )

    def start(self):
        print(
            f"MVTCP_BATCH_PROFILE packets={MAX_BATCH_PACKETS} "
            f"max_bytes={MAX_BATCH_BYTES} flush_ms={BATCH_FLUSH_SECONDS * 1000:.1f}",
            flush=True,
        )
        if self.delay_tx is not None:
            self.delay_tx.start()
        self.tx.start()
        self.batch_tx.start()
        self.rx.start()

    def read_tun(self):
        while not self.stop.is_set():
            try:
                ready, _, _ = select.select([self.tun.fd], [], [], 0.2)
                if not ready:
                    continue
                raw = self.tun.read_packet(65535)
                fields = parse_ip(raw)
                if fields is None:
                    continue
                src, dst, proto, ttl = fields
                if not self.packet_allowed("tun", src, dst, proto, raw):
                    continue
                if self.args.transport == "egress":
                    self.egress_tun_packets += 1
                packet = Packet(src, dst, proto, ttl, int(uuid.uuid4().hex[:16], 16), raw)
                flags = raw[33] if proto == 6 and len(raw) >= 34 else 0
                ihl = (raw[0] & 15) * 4
                tcp_header_len = ((raw[ihl + 12] >> 4) * 4) if proto == 6 and len(raw) >= ihl + 13 else 0
                tcp_payload_len = max(0, len(raw) - ihl - tcp_header_len) if proto == 6 else 0
                print("MVTCP_TRACE_TX role=" + self.args.role + " proto=" + str(proto) + " src=" + str(src) + " dst=" + str(dst) + " bytes=" + str(len(raw)) + " tcp_flags=" + hex(flags) + " tcp_payload=" + str(tcp_payload_len), flush=True)
                encoded = encode_packet(packet, max_packet_bytes=65535)
                try:
                    self.tx_queue.put((encoded, proto, tcp_payload_len, flags), timeout=1)
                except queue.Full:
                    raise RuntimeError("MVTCP transmit batch queue is full")
                print(
                    "MVTCP_TRACE_QUEUE role=" + self.args.role
                    + " proto=" + str(proto) + " bytes=" + str(len(encoded)), flush=True
                )
            except Exception as exc:
                if not self.stop.is_set():
                    self.errors.append("TUN transmit: " + str(exc))
                    self.stop.set()

    def send_batches(self):
        while not self.stop.is_set() or not self.tx_queue.empty():
            try:
                first = self.tx_queue.get(timeout=0.02)
            except queue.Empty:
                continue
            batch = [first]
            deadline = time.monotonic() + BATCH_FLUSH_SECONDS
            while len(batch) < MAX_BATCH_PACKETS:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                try:
                    batch.append(self.tx_queue.get(timeout=remaining))
                except queue.Empty:
                    break
            try:
                frames = [item[0] for item in batch]
                payload = encode_packet_batch(frames, max_batch_bytes=MAX_BATCH_BYTES)
                result = self.sender.send(
                    self.args.peer_id, payload, CONTENT_TYPE,
                    message_id="mvtcp-batch-" + uuid.uuid4().hex,
                )
                if not result.get("ok"):
                    raise RuntimeError("relay rejected packet batch: " + str(result))
                for _frame, proto, tcp_payload_len, flags in batch:
                    if proto == 6:
                        if tcp_payload_len > 0:
                            self.tcp_payload_tx.set()
                            self.tcp_payload_bytes += tcp_payload_len
                        if flags & 0x01:
                            self.tcp_fin_tx.set()
                            self.tcp_fin_packets += 1
                self.tx_packets += len(batch)
                print(
                    "MVTCP_BATCH_TX role=" + self.args.role
                    + " packets=" + str(len(batch))
                    + " bytes=" + str(len(payload))
                    + " relay_sequence=" + str(result.get("sequence")), flush=True
                )
            except Exception as exc:
                if not self.stop.is_set():
                    self.errors.append("MVTCP batch transmit: " + str(exc))
                    self.stop.set()
                break

    def write_to_tun(self, raw, delay_override_ms=None):
        delay_ms = 0
        if delay_override_ms is not None:
            delay_ms = delay_override_ms
        else:
            fields = parse_ip(raw)
            if fields is not None and fields[2] == 6:
                ip_header_len = (raw[0] & 15) * 4
                if len(raw) >= ip_header_len + 20:
                    tcp_header_len = ((raw[ip_header_len + 12] >> 4) * 4)
                    if tcp_header_len >= 20 and len(raw) >= ip_header_len + tcp_header_len:
                        payload_len = len(raw) - ip_header_len - tcp_header_len
                        if payload_len > 0:
                            delay_ms = self.args.tcp_delay_ms
                            if self.args.tcp_jitter_ms:
                                sequence = int.from_bytes(
                                    raw[ip_header_len + 4:ip_header_len + 8], "big"
                                )
                                delay_ms += sequence % (self.args.tcp_jitter_ms + 1)
        if delay_ms <= 0:
            self.tun.write_packet(raw)
            return
        due = time.monotonic() + delay_ms / 1000.0
        with self.delay_condition:
            if len(self.delay_heap) >= 4096:
                raise RuntimeError("bounded delayed-packet queue is full")
            self.delay_order += 1
            heapq.heappush(self.delay_heap, (due, self.delay_order, raw))
            self.delay_condition.notify()
        self.tcp_delay_packets += 1
        self.tcp_delay_total_ms += delay_ms

    def drain_delayed_packets(self):
        while True:
            with self.delay_condition:
                while not self.delay_heap:
                    if self.delay_stop.is_set():
                        return
                    self.delay_condition.wait(timeout=0.1)
                due, _order, raw = self.delay_heap[0]
                remaining = due - time.monotonic()
                if remaining > 0:
                    self.delay_condition.wait(timeout=remaining)
                    continue
                heapq.heappop(self.delay_heap)
            try:
                self.tun.write_packet(raw)
                self.tcp_delay_delivered += 1
            except Exception as exc:
                self.errors.append("delayed TUN delivery: " + str(exc))
                self.stop.set()
                with self.delay_condition:
                    self.delay_condition.notify_all()
                return

    def read_relay(self):
        pending_ack = None
        while not self.stop.is_set():
            try:
                # The next poll ACKs the previous batch and fetches another
                # one in the same HTTP request, avoiding a separate round trip.
                item = self.receiver.receive(2, acknowledge_id=pending_ack)
                pending_ack = None
                if item is None:
                    continue
                metadata, frame = item
                try:
                    if metadata.get("from") != self.args.peer_id:
                        raise RuntimeError("relay sender identity mismatch")
                    if metadata.get("content_type") != CONTENT_TYPE:
                        raise RuntimeError("unexpected relay content type")
                    packet_frames = decode_packet_batch(frame, max_batch_bytes=MAX_BATCH_BYTES)
                    print(
                        "MVTCP_BATCH_RX role=" + self.args.role
                        + " packets=" + str(len(packet_frames))
                        + " bytes=" + str(len(frame)), flush=True
                    )
                    for packet_frame in packet_frames:
                        packet = decode_packet(packet_frame, max_packet_bytes=65535)
                        if not self.packet_allowed(
                            "relay", packet.source, packet.destination, packet.protocol, packet.payload
                        ):
                            raise RuntimeError("virtual IP source/destination/port ACL mismatch")
                        if self.args.transport == "egress":
                            self.egress_relay_packets += 1
                        flags = packet.payload[33] if packet.protocol == 6 and len(packet.payload) >= 34 else 0
                        if self.drop_first_tcp_data and packet.protocol == 6:
                            ip_header_len = (packet.payload[0] & 15) * 4
                            tcp_header_len = ((packet.payload[ip_header_len + 12] >> 4) * 4)
                            tcp_payload_len = len(packet.payload) - ip_header_len - tcp_header_len
                            if tcp_payload_len > 0:
                                tcp_sequence = int.from_bytes(
                                    packet.payload[ip_header_len + 4:ip_header_len + 8], "big"
                                )
                                if self.dropped_tcp_sequence is None:
                                    self.dropped_tcp_sequence = tcp_sequence
                                    print(
                                        "MVTCP_TCP_FAULT_DROP_FIRST_DATA seq=" + str(tcp_sequence)
                                        + " bytes=" + str(tcp_payload_len), flush=True
                                    )
                                    continue
                                if tcp_sequence == self.dropped_tcp_sequence:
                                    self.retransmitted_dropped_tcp_sequence = True
                                    print(
                                        "MVTCP_TCP_RETRANSMISSION_OBSERVED seq=" + str(tcp_sequence)
                                        + " bytes=" + str(tcp_payload_len), flush=True
                                    )
                        if (self.reorder_first_two_tcp_data and not self.reordered_tcp_packets
                                and packet.protocol == 6):
                            ip_header_len = (packet.payload[0] & 15) * 4
                            tcp_header_len = ((packet.payload[ip_header_len + 12] >> 4) * 4)
                            tcp_payload_len = len(packet.payload) - ip_header_len - tcp_header_len
                            if tcp_payload_len > 0:
                                tcp_sequence = int.from_bytes(
                                    packet.payload[ip_header_len + 4:ip_header_len + 8], "big"
                                )
                                tcp_flow = (
                                    packet.payload[12:20],
                                    packet.payload[ip_header_len:ip_header_len + 4],
                                )
                                if self.held_tcp_packet is None:
                                    self.held_tcp_packet = packet.payload
                                    self.held_tcp_sequence = tcp_sequence
                                    self.held_tcp_flow = tcp_flow
                                    print(
                                        "MVTCP_TCP_REORDER_HOLD_FIRST_DATA seq=" + str(tcp_sequence)
                                        + " bytes=" + str(tcp_payload_len), flush=True
                                    )
                                    continue
                                if tcp_flow == self.held_tcp_flow and tcp_sequence != self.held_tcp_sequence:
                                    self.write_to_tun(packet.payload, delay_override_ms=self.args.tcp_delay_ms)
                                    self.write_to_tun(self.held_tcp_packet, delay_override_ms=self.args.tcp_delay_ms)
                                    self.reordered_tcp_packets = True
                                    print(
                                        "MVTCP_TCP_REORDER_PASS first_seq=" + str(self.held_tcp_sequence)
                                        + " second_seq=" + str(tcp_sequence)
                                        + " same_flow=true", flush=True
                                    )
                                    self.held_tcp_packet = None
                                    self.held_tcp_sequence = None
                                    self.held_tcp_flow = None
                                    continue
                        print("MVTCP_TRACE_RX role=" + self.args.role + " proto=" + str(packet.protocol) + " src=" + str(packet.source) + " dst=" + str(packet.destination) + " bytes=" + str(len(packet.payload)) + " tcp_flags=" + hex(flags), flush=True)
                        self.write_to_tun(packet.payload)
                finally:
                    pending_ack = metadata["message_id"]
                    self.acks += 1
            except Exception as exc:
                if not self.stop.is_set():
                    self.errors.append("relay receive: " + str(exc))
                    self.stop.set()
        if pending_ack is not None:
            try:
                self.receiver.acknowledge(pending_ack)
            except Exception as exc:
                self.errors.append("final relay acknowledgement: " + str(exc))

    def close(self):
        self.stop.set()
        self.tx.join(timeout=2)
        self.batch_tx.join(timeout=10)
        self.rx.join(timeout=2)
        self.delay_stop.set()
        with self.delay_condition:
            self.delay_condition.notify_all()
        if self.delay_tx is not None:
            self.delay_tx.join(timeout=5)
        if self.tcp_delay_packets:
            print(
                "MVTCP_TCP_DELAY_PROFILE packets=" + str(self.tcp_delay_packets)
                + " delivered=" + str(self.tcp_delay_delivered)
                + " total_delay_ms=" + str(self.tcp_delay_total_ms), flush=True
            )
        if self.args.transport == "egress":
            print(
                "MVTCP_EGRESS_PACKET_PROFILE "
                f"role={self.args.role} tun_packets={self.egress_tun_packets} "
                f"relay_packets={self.egress_relay_packets}",
                flush=True,
            )
        self.sender.close()
        self.receiver.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True)
    parser.add_argument("--user-id", required=True)
    parser.add_argument("--peer-id", required=True)
    parser.add_argument("--local-ip", required=True)
    parser.add_argument("--peer-ip", required=True)
    parser.add_argument("--role", choices=("echo", "client"), required=True)
    parser.add_argument("--transport", choices=("udp", "tcp", "egress"), default="udp")
    parser.add_argument("--egress-ip")
    parser.add_argument("--egress-port", type=int, default=443)
    parser.add_argument("--egress-gateway", action="store_true")
    parser.add_argument("--stop-file")
    parser.add_argument("--ready-file")
    parser.add_argument("--host-network", action="store_true",
                        help="create the TUN in the runner host network namespace")
    parser.add_argument("--hold-open", action="store_true",
                        help="keep the authenticated TUN relay running without a traffic test")
    parser.add_argument(
        "--drop-first-tcp-data", action="store_true",
        help="test-only: discard the first inbound TCP data segment",
    )
    parser.add_argument(
        "--reorder-first-two-tcp-data", action="store_true",
        help="test-only: deliver the second inbound TCP data segment before the first",
    )
    parser.add_argument("--tcp-delay-ms", type=int, default=0,
                        help="test-only: fixed delay for each inbound TCP data packet")
    parser.add_argument("--tcp-jitter-ms", type=int, default=0,
                        help="test-only: deterministic extra delay from 0 to this many ms")
    args = parser.parse_args()
    if not 0 <= args.tcp_delay_ms <= 1000 or not 0 <= args.tcp_jitter_ms <= 1000:
        raise SystemExit("TCP delay and jitter must each be between 0 and 1000 ms")
    if args.transport == "egress":
        if not args.egress_ip:
            raise SystemExit("--egress-ip is required for egress transport")
        try:
            args.egress_ip = str(ipaddress.IPv4Address(args.egress_ip))
        except ValueError as exc:
            raise SystemExit("--egress-ip must be an IPv4 address") from exc
        if not 1 <= args.egress_port <= 65535:
            raise SystemExit("--egress-port must be between 1 and 65535")
        if args.role == "echo" and not args.egress_gateway:
            raise SystemExit("the echo role requires --egress-gateway for egress transport")
        if args.role == "client" and args.egress_gateway:
            raise SystemExit("--egress-gateway is valid only with the echo role")
        if args.role == "echo" and not args.stop_file:
            raise SystemExit("the egress gateway requires --stop-file")
        if args.drop_first_tcp_data or args.reorder_first_two_tcp_data:
            raise SystemExit("TCP fault injection flags are not supported in egress mode")
    elif args.egress_ip or args.egress_gateway or args.stop_file:
        raise SystemExit("egress options require --transport egress")
    token = os.environ.get("MFC_TOKEN", "")
    if len(token) < 24:
        raise SystemExit("MFC_TOKEN is missing or too short")

    namespace = "mvtcp-" + args.user_id + "-" + uuid.uuid4().hex[:6]
    tun = None
    endpoint = None
    echo = None
    egress_gateway = None
    try:
        if not args.host_network:
            subprocess.run(["ip", "netns", "add", namespace], check=True)
        tun = LinuxTun("mvtun%d", mtu=1300)
        if not args.host_network:
            subprocess.run(["ip", "link", "set", "dev", tun.name, "netns", namespace], check=True)
        def ns(*argv, **kwargs):
            if args.host_network:
                return subprocess.run(list(argv), **kwargs)
            return subprocess.run(["ip", "netns", "exec", namespace, *argv], **kwargs)
        ns("ip", "link", "set", "dev", tun.name, "mtu", "1300", "up", check=True)
        ns("ip", "addr", "add", args.local_ip + "/32", "dev", tun.name, check=True)
        ns("ip", "route", "add", args.peer_ip + "/32", "dev", tun.name, check=True)
        if args.transport == "egress" and args.role == "client":
            ns("ip", "route", "add", args.egress_ip + "/32", "dev", tun.name, check=True)
        if args.transport == "egress" and args.role == "echo":
            egress_gateway = RestrictedEgressGateway(
                namespace=namespace,
                peer_ip=args.peer_ip,
                egress_ip=args.egress_ip,
                egress_port=args.egress_port,
            ).setup()

        print("MVTCP_AGENT_CONNECT_START role=" + args.role + " endpoint=sender", flush=True)
        sender = NetworkAgent(args.url, args.user_id, token, timeout=20)
        receiver = NetworkAgent(args.url, args.user_id, token, timeout=20)
        sender.connect("mvtcp-sender-" + args.user_id)
        print("MVTCP_AGENT_CONNECT_PASS role=" + args.role + " endpoint=sender", flush=True)
        print("MVTCP_AGENT_CONNECT_START role=" + args.role + " endpoint=receiver", flush=True)
        receiver.connect("mvtcp-receiver-" + args.user_id)
        print("MVTCP_AGENT_CONNECT_PASS role=" + args.role + " endpoint=receiver", flush=True)
        endpoint = Endpoint(args, tun, sender, receiver)
        endpoint.start()

        if args.hold_open:
            if args.ready_file:
                Path(args.ready_file).write_text("ready", encoding="utf-8")
            print("MVTCP_TUN_HOLD_OPEN=READY role=" + args.role, flush=True)
            while True:
                if endpoint.errors:
                    raise RuntimeError("; ".join(endpoint.errors))
                time.sleep(0.5)

        if args.transport == "egress":
            if args.role == "echo":
                if args.ready_file:
                    Path(args.ready_file).write_text("ready", encoding="utf-8")
                print("MVTCP_EGRESS_GATEWAY_WAITING_FOR_CLIENT=PASS", flush=True)
                deadline = time.monotonic() + 240
                while time.monotonic() < deadline and not os.path.exists(args.stop_file):
                    if endpoint.errors:
                        raise RuntimeError("; ".join(endpoint.errors))
                    time.sleep(0.1)
                if not os.path.exists(args.stop_file):
                    raise RuntimeError("egress client did not finish before gateway timeout")
                time.sleep(0.5)
                if endpoint.egress_relay_packets < 1 or endpoint.egress_tun_packets < 1:
                    raise RuntimeError(
                        "egress path incomplete: relay_packets="
                        + str(endpoint.egress_relay_packets)
                        + " tun_packets=" + str(endpoint.egress_tun_packets)
                    )
                print(
                    "MVTCP_EGRESS_GATEWAY_PASS "
                    f"forwarded={endpoint.egress_relay_packets} returned={endpoint.egress_tun_packets}",
                    flush=True,
                )
            else:
                egress_url = "https://one.one.one.one/cdn-cgi/trace"
                command = [
                    "env",
                    "-u", "HTTP_PROXY", "-u", "HTTPS_PROXY", "-u", "ALL_PROXY",
                    "-u", "http_proxy", "-u", "https_proxy", "-u", "all_proxy",
                    "curl", "-4", "--noproxy", "*",
                    "--resolve", f"one.one.one.one:{args.egress_port}:{args.egress_ip}",
                    "--connect-timeout", "15", "--max-time", "45",
                    "--fail", "--silent", "--show-error",
                    "-o", "/tmp/mvtcp-egress-response.txt",
                    "-w", "%{http_code}",
                    egress_url,
                ]
                result = ns(*command, capture_output=True, text=True, timeout=55)
                status = result.stdout.strip()
                if result.returncode != 0 or status != "200":
                    raise RuntimeError(
                        "restricted outbound HTTPS request failed: "
                        + result.stderr + " status=" + status
                    )
                response = Path("/tmp/mvtcp-egress-response.txt").read_text(encoding="utf-8")
                if "ip=" not in response or "colo=" not in response:
                    raise RuntimeError("outbound HTTPS response did not contain the expected trace fields")
                if endpoint.egress_tun_packets < 1 or endpoint.egress_relay_packets < 1:
                    raise RuntimeError(
                        "egress overlay path incomplete: tun_packets="
                        + str(endpoint.egress_tun_packets)
                        + " relay_packets=" + str(endpoint.egress_relay_packets)
                    )
                endpoint.tcp_fin_tx.wait(timeout=5)
                print(
                    "MVTCP_EGRESS_HTTP_PASS status=200 "
                    f"target={args.egress_ip}:{args.egress_port} "
                    f"response_bytes={len(response.encode('utf-8'))}",
                    flush=True,
                )
                print(
                    "MVTCP_EGRESS_CLIENT_PASS "
                    f"outbound_packets={endpoint.egress_tun_packets} "
                    f"return_packets={endpoint.egress_relay_packets}",
                    flush=True,
                )
        elif args.role == "echo":
            if args.transport == "tcp":
                echo_code = None
            else:
                echo_code = (
                    "import socket; s=socket.socket(socket.AF_INET,socket.SOCK_DGRAM); "
                    f"s.bind(('{args.local_ip}',{PORT_B})); "
                    "print('MVTCP_ECHO_READY',flush=True); "
                    "d,a=s.recvfrom(2048); "
                    "assert d==b'matrixflow-cross-runner-ping',(d,a); "
                    f"s.sendto(b'matrixflow-cross-runner-pong',('{args.peer_ip}',{PORT_A})); "
                    "print('MVTCP_ECHO_PASS',flush=True)"
                )
            if args.transport == "tcp":
                echo_command = ["python3", "-u", "mvtcp_tcp_stress.py", "--role", "server",
                                "--local-ip", args.local_ip, "--peer-ip", args.peer_ip]
            else:
                echo_command = ["python3", "-u", "-c", echo_code]
            echo = subprocess.Popen(
                echo_command if args.host_network else ["ip", "netns", "exec", namespace, *echo_command],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            )
            ready_deadline = time.monotonic() + 10
            ready = False
            while time.monotonic() < ready_deadline:
                line = echo.stdout.readline()
                expected = "MVTCP_TCP_STRESS_SERVER_READY" if args.transport == "tcp" else "MVTCP_ECHO_READY"
                if expected in line:
                    ready = True
                    break
                if echo.poll() is not None:
                    break
            if not ready:
                err = echo.stderr.read() if echo.poll() is not None else ""
                raise RuntimeError(args.transport.upper() + " echo server failed to become ready: " + err)
            if args.ready_file:
                open(args.ready_file, "w", encoding="utf-8").write("ready")
            out, err = echo.communicate(timeout=300)
            passed = "MVTCP_TCP_STRESS_SERVER_PASS" if args.transport == "tcp" else "MVTCP_ECHO_PASS"
            if echo.returncode != 0 or passed not in out:
                raise RuntimeError(args.transport.upper() + " echo server failed: " + err + out)
            if args.transport == "tcp":
                print(out, end="", flush=True)
                # The server can finish writing before the TUN pump has drained
                # every flow's queued response. Do not tear down the relay after
                # observing only the first flow's payload/FIN.
                expected_bytes = 8 * 1048576
                drain_deadline = time.monotonic() + 300
                while time.monotonic() < drain_deadline:
                    if endpoint.tcp_payload_bytes >= expected_bytes and endpoint.tcp_fin_packets >= 8:
                        break
                    time.sleep(0.05)
                if endpoint.tcp_payload_bytes < expected_bytes or endpoint.tcp_fin_packets < 8:
                    raise RuntimeError(
                        "TCP response drain incomplete: payload_bytes="
                        + str(endpoint.tcp_payload_bytes) + " fin_packets="
                        + str(endpoint.tcp_fin_packets)
                    )
                print("MVTCP_TCP_RESPONSE_DRAIN_PASS bytes=" + str(endpoint.tcp_payload_bytes)
                      + " fin_packets=" + str(endpoint.tcp_fin_packets), flush=True)
                if args.reorder_first_two_tcp_data and not endpoint.reordered_tcp_packets:
                    raise RuntimeError("echo endpoint did not reorder two TCP data segments")
                if args.drop_first_tcp_data:
                    if endpoint.dropped_tcp_sequence is None:
                        raise RuntimeError("fault injection did not drop a TCP data segment")
                    if not endpoint.retransmitted_dropped_tcp_sequence:
                        raise RuntimeError("TCP sender did not retransmit the deliberately dropped segment")
                    print(
                        "MVTCP_TCP_LOSS_RECOVERY_PASS seq="
                        + str(endpoint.dropped_tcp_sequence), flush=True
                    )
            deadline = time.monotonic() + 10
            while endpoint.acks < 1 and time.monotonic() < deadline:
                time.sleep(0.05)
            if endpoint.acks < 1:
                raise RuntimeError("echo endpoint did not acknowledge request")
        else:
            if args.transport == "tcp":
                result = ns("python3", "-u", "mvtcp_tcp_stress.py", "--role", "client",
                            "--local-ip", args.local_ip, "--peer-ip", args.peer_ip,
                            capture_output=True, text=True, timeout=240)
                if result.returncode != 0 or "MVTCP_TCP_STRESS_CLIENT_PASS" not in result.stdout:
                    raise RuntimeError("TCP client failed: " + result.stderr + result.stdout)
                print(result.stdout, end="", flush=True)
                if args.drop_first_tcp_data:
                    if endpoint.dropped_tcp_sequence is None:
                        raise RuntimeError("client-side fault injection did not drop a TCP data segment")
                    if not endpoint.retransmitted_dropped_tcp_sequence:
                        raise RuntimeError("remote TCP sender did not retransmit the deliberately dropped segment")
                    print(
                        "MVTCP_TCP_LOSS_RECOVERY_PASS role=" + args.role
                        + " seq=" + str(endpoint.dropped_tcp_sequence), flush=True
                    )
                if args.reorder_first_two_tcp_data:
                    if not endpoint.reordered_tcp_packets:
                        raise RuntimeError("client endpoint did not reorder two TCP data segments")
            else:
                client_code = (
                    "import socket; s=socket.socket(socket.AF_INET,socket.SOCK_DGRAM); "
                    "s.settimeout(45); "
                    f"s.bind(('{args.local_ip}',{PORT_A})); "
                    f"s.sendto(b'matrixflow-cross-runner-ping',('{args.peer_ip}',{PORT_B})); "
                    "d,a=s.recvfrom(2048); "
                    "assert d==b'matrixflow-cross-runner-pong',(d,a); "
                    "print('MVTCP_CLIENT_PASS',flush=True)"
                )
                result = ns("python3", "-u", "-c", client_code,
                            capture_output=True, text=True, timeout=55)
                if result.returncode != 0 or "MVTCP_CLIENT_PASS" not in result.stdout:
                    raise RuntimeError("UDP client failed: " + result.stderr + result.stdout)
            deadline = time.monotonic() + 10
            while endpoint.acks < 1 and time.monotonic() < deadline:
                time.sleep(0.05)
            if endpoint.acks < 1:
                raise RuntimeError("client endpoint did not acknowledge reply")

        if endpoint.errors:
            raise RuntimeError("; ".join(endpoint.errors))
        print("MVTCP_CROSS_RUNNER_TUN=PASS")
        print("transport=" + args.transport.upper())
        print("role=" + args.role)
        print("local_ip=" + args.local_ip + " peer_ip=" + args.peer_ip)
        print("relay_acknowledged=" + str(endpoint.acks))
        if args.transport == "tcp":
            print("MVTCP_CROSS_RUNNER_TCP=PASS")
        else:
            print("MVTCP_CROSS_RUNNER_UDP=PASS")
    finally:
        if echo and echo.poll() is None:
            echo.terminate()
            try:
                echo.wait(timeout=2)
            except subprocess.TimeoutExpired:
                echo.kill()
        if endpoint:
            endpoint.close()
        if egress_gateway:
            egress_gateway.close()
        if tun:
            tun.close()
        if not args.host_network:
            subprocess.run(["ip", "netns", "del", namespace], check=False, capture_output=True)


if __name__ == "__main__":
    main()

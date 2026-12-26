#!/usr/bin/env python3
"""One endpoint of a cross-runner MatrixFlow virtual-IP relay test."""
from __future__ import annotations

import argparse
import ipaddress
import os
import select
import socket
import subprocess
import threading
import time
import uuid

from agent import NetworkAgent
from ip_packet import Packet, decode_packet, encode_packet
from tun_adapter import LinuxTun

CONTENT_TYPE = "application/vnd.matrixflow.mvt1"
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
        self.stop = threading.Event()
        self.errors = []
        self.acks = 0
        self.tx_packets = 0
        self.tcp_payload_tx = threading.Event()
        self.tcp_fin_tx = threading.Event()
        self.tx = threading.Thread(target=self.read_tun, daemon=True)
        self.rx = threading.Thread(target=self.read_relay, daemon=True)

    def start(self):
        self.tx.start()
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
                if src != self.local or dst != self.peer:
                    continue
                packet = Packet(src, dst, proto, ttl, int(uuid.uuid4().hex[:16], 16), raw)
                flags = raw[33] if proto == 6 and len(raw) >= 34 else 0
                ihl = (raw[0] & 15) * 4
                tcp_header_len = ((raw[ihl + 12] >> 4) * 4) if proto == 6 and len(raw) >= ihl + 13 else 0
                tcp_payload_len = max(0, len(raw) - ihl - tcp_header_len) if proto == 6 else 0
                print("MVTCP_TRACE_TX role=" + self.args.role + " proto=" + str(proto) + " src=" + str(src) + " dst=" + str(dst) + " bytes=" + str(len(raw)) + " tcp_flags=" + hex(flags) + " tcp_payload=" + str(tcp_payload_len), flush=True)
                result = self.sender.send(
                    self.args.peer_id, encode_packet(packet, max_packet_bytes=65535),
                    CONTENT_TYPE, message_id="mvtcp-" + uuid.uuid4().hex,
                )
                if result.get("ok") and proto == 6:
                    if tcp_payload_len > 0:
                        self.tcp_payload_tx.set()
                    if flags & 0x01:
                        self.tcp_fin_tx.set()
                self.tx_packets += 1
                print("MVTCP_TRACE_QUEUED role=" + self.args.role + " result=" + str(result), flush=True)
            except Exception as exc:
                if not self.stop.is_set():
                    self.errors.append("TUN transmit: " + str(exc))
                    self.stop.set()

    def read_relay(self):
        while not self.stop.is_set():
            try:
                item = self.receiver.receive(2)
                if item is None:
                    continue
                metadata, frame = item
                try:
                    if metadata.get("from") != self.args.peer_id:
                        raise RuntimeError("relay sender identity mismatch")
                    if metadata.get("content_type") != CONTENT_TYPE:
                        raise RuntimeError("unexpected relay content type")
                    packet = decode_packet(frame, max_packet_bytes=65535)
                    if packet.source != self.peer or packet.destination != self.local:
                        raise RuntimeError("virtual IP source/destination ACL mismatch")
                    flags = packet.payload[33] if packet.protocol == 6 and len(packet.payload) >= 34 else 0
                    print("MVTCP_TRACE_RX role=" + self.args.role + " proto=" + str(packet.protocol) + " src=" + str(packet.source) + " dst=" + str(packet.destination) + " bytes=" + str(len(packet.payload)) + " tcp_flags=" + hex(flags), flush=True)
                    self.tun.write_packet(packet.payload)
                finally:
                    self.receiver.acknowledge(metadata["message_id"])
                    self.acks += 1
            except Exception as exc:
                if not self.stop.is_set():
                    self.errors.append("relay receive: " + str(exc))
                    self.stop.set()

    def close(self):
        self.stop.set()
        self.tx.join(timeout=2)
        self.rx.join(timeout=2)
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
    parser.add_argument("--transport", choices=("udp", "tcp"), default="udp")
    parser.add_argument("--ready-file")
    args = parser.parse_args()
    token = os.environ.get("MFC_TOKEN", "")
    if len(token) < 24:
        raise SystemExit("MFC_TOKEN is missing or too short")

    namespace = "mvtcp-" + args.user_id + "-" + uuid.uuid4().hex[:6]
    tun = None
    endpoint = None
    echo = None
    try:
        subprocess.run(["ip", "netns", "add", namespace], check=True)
        tun = LinuxTun("mvt%d", mtu=1300)
        subprocess.run(["ip", "link", "set", "dev", tun.name, "netns", namespace], check=True)
        def ns(*argv, **kwargs):
            return subprocess.run(["ip", "netns", "exec", namespace, *argv], **kwargs)
        ns("ip", "link", "set", "dev", tun.name, "mtu", "1300", "up", check=True)
        ns("ip", "addr", "add", args.local_ip + "/32", "dev", tun.name, check=True)
        ns("ip", "route", "add", args.peer_ip + "/32", "dev", tun.name, check=True)

        sender = NetworkAgent(args.url, args.user_id, token, timeout=30)
        receiver = NetworkAgent(args.url, args.user_id, token, timeout=30)
        sender.connect("mvtcp-sender-" + args.user_id)
        receiver.connect("mvtcp-receiver-" + args.user_id)
        endpoint = Endpoint(args, tun, sender, receiver)
        endpoint.start()

        if args.role == "echo":
            if args.transport == "tcp":
                echo_code = (
                    "import socket; s=socket.socket(socket.AF_INET,socket.SOCK_STREAM); "
                    "s.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1); "
                    f"s.bind(('{args.local_ip}',{PORT_B})); s.listen(1); "
                    "print('MVTCP_TCP_ECHO_READY',flush=True); "
                    "import hashlib; total=0; expected=bytes(range(256))*64; "
                    "exec('for n in range(4):\\n c,a=s.accept()\\n c.settimeout(30)\\n parts=[]\\n while True:\\n  d=c.recv(4096)\\n  if not d: break\\n  parts.append(d)\\n data=b''.join(parts)\\n assert data==expected,(n,len(data),hashlib.sha256(data).hexdigest())\\n c.sendall(data)\\n c.shutdown(socket.SHUT_WR)\\n total+=len(data)\\n print(\\\"MVTCP_TCP_ECHO_CONNECTION_PASS index=\\\"+str(n)+\\\" bytes=\\\"+str(len(data)),flush=True)\\n c.close()'); "
                    "s.close(); print('MVTCP_TCP_ECHO_SENT bytes='+str(total),flush=True); "
                    "print('MVTCP_TCP_ECHO_PASS connections=4',flush=True)"
                )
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
            echo = subprocess.Popen(
                ["ip", "netns", "exec", namespace, "python3", "-u", "-c", echo_code],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            )
            ready_deadline = time.monotonic() + 10
            ready = False
            while time.monotonic() < ready_deadline:
                line = echo.stdout.readline()
                expected = "MVTCP_TCP_ECHO_READY" if args.transport == "tcp" else "MVTCP_ECHO_READY"
                if expected in line:
                    ready = True
                    break
                if echo.poll() is not None:
                    break
            if not ready:
                raise RuntimeError(args.transport.upper() + " echo server failed to become ready")
            if args.ready_file:
                open(args.ready_file, "w", encoding="utf-8").write("ready")
            out, err = echo.communicate(timeout=90)
            passed = "MVTCP_TCP_ECHO_PASS" if args.transport == "tcp" else "MVTCP_ECHO_PASS"
            if echo.returncode != 0 or passed not in out:
                raise RuntimeError(args.transport.upper() + " echo server failed: " + err + out)
            if args.transport == "tcp":
                print(out, end="", flush=True)
                if not endpoint.tcp_payload_tx.wait(10):
                    raise RuntimeError("TCP echo application replied, but no TCP response payload was transmitted through TUN")
                if not endpoint.tcp_fin_tx.wait(10):
                    raise RuntimeError("TCP echo application closed, but its FIN was not transmitted through TUN")
            deadline = time.monotonic() + 10
            while endpoint.acks < 1 and time.monotonic() < deadline:
                time.sleep(0.05)
            if endpoint.acks < 1:
                raise RuntimeError("echo endpoint did not acknowledge request")
        else:
            if args.transport == "tcp":
                client_code = (
                    "import socket,hashlib,threading; results=[]; errors=[]; payload=bytes(range(256))*64; "
                    "exec('def run(i):\\n try:\\n  s=socket.socket(socket.AF_INET,socket.SOCK_STREAM)\\n  s.settimeout(60)\\n  s.bind((ARGS_LOCAL,PORT_A))\\n  s.connect((ARGS_PEER,PORT_B))\\n  for j in range(0,len(payload),1024): s.sendall(payload[j:j+1024])\\n  s.shutdown(socket.SHUT_WR)\\n  parts=[]\\n  while True:\\n   d=s.recv(4096)\\n   if not d: break\\n   parts.append(d)\\n  reply=b''.join(parts)\\n  assert reply==payload,(i,len(reply),hashlib.sha256(reply).hexdigest())\\n  results.append((i,len(reply),hashlib.sha256(reply).hexdigest()))\\n  s.close()\\n except Exception as e: errors.append(str(e))'); "
                    .replace('ARGS_LOCAL', '"' + args.local_ip + '"').replace('ARGS_PEER', '"' + args.peer_ip + '"').replace('PORT_A', str(PORT_A)).replace('PORT_B', str(PORT_B)) +
                    "threads=[threading.Thread(target=run,args=(i,)) for i in range(4)]; "
                    "[t.start() for t in threads]; [t.join(75) for t in threads]; "
                    "assert all(not t.is_alive() for t in threads), 'TCP client thread timeout'; "
                    "assert not errors,errors; assert len(results)==4,results; "
                    "print('MVTCP_TCP_CLIENT_PASS connections='+str(len(results))+' bytes_each='+str(len(payload)),flush=True)"
                )
                result = ns("python3", "-u", "-c", client_code,
                            capture_output=True, text=True, timeout=55)
                if result.returncode != 0 or "MVTCP_TCP_CLIENT_PASS" not in result.stdout:
                    raise RuntimeError("TCP client failed: " + result.stderr + result.stdout)
                print(result.stdout, end="", flush=True)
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
        if tun:
            tun.close()
        subprocess.run(["ip", "netns", "del", namespace], check=False, capture_output=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Privileged Linux TUN smoke test: kernel UDP -> TUN -> injected UDP reply."""
from __future__ import annotations

import ipaddress
import select
import socket
import struct
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tun_adapter import LinuxTun  # noqa: E402

LOCAL_IP = ipaddress.IPv4Address("198.18.0.1")
PEER_IP = ipaddress.IPv4Address("198.18.0.2")
PEER_PORT = 39002


def checksum(data: bytes) -> int:
    if len(data) & 1:
        data += b"\0"
    total = sum(struct.unpack(f"!{len(data) // 2}H", data))
    while total >> 16:
        total = (total & 0xFFFF) + (total >> 16)
    return (~total) & 0xFFFF


def make_udp_ipv4(src: str, dst: str, src_port: int, dst_port: int,
                  payload: bytes) -> bytes:
    src_bytes = ipaddress.IPv4Address(src).packed
    dst_bytes = ipaddress.IPv4Address(dst).packed
    udp_len = 8 + len(payload)
    udp = struct.pack("!HHHH", src_port, dst_port, udp_len, 0) + payload
    pseudo = src_bytes + dst_bytes + struct.pack("!BBH", 0, 17, udp_len)
    udp_sum = checksum(pseudo + udp) or 0xFFFF
    udp = struct.pack("!HHHH", src_port, dst_port, udp_len, udp_sum) + payload
    total_len = 20 + len(udp)
    ip_header = struct.pack(
        "!BBHHHBBH4s4s", 0x45, 0, total_len, 0x4D46, 0, 64, 17, 0,
        src_bytes, dst_bytes
    )
    ip_sum = checksum(ip_header)
    ip_header = struct.pack(
        "!BBHHHBBH4s4s", 0x45, 0, total_len, 0x4D46, 0, 64, 17, ip_sum,
        src_bytes, dst_bytes
    )
    return ip_header + udp


def run_ip(*args: str) -> None:
    subprocess.run(["ip", *args], check=True, text=True,
                   stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def main() -> int:
    tun = None
    interface = None
    try:
        if not Path("/dev/net/tun").exists():
            raise RuntimeError("/dev/net/tun is not available on this runner")
        if subprocess.run(["id", "-u"], capture_output=True, text=True).stdout.strip() != "0":
            raise RuntimeError("live TUN test must run as root")
        tun = LinuxTun("mftun%d", mtu=1400)
        interface = tun.name
        run_ip("link", "set", "dev", interface, "mtu", "1400", "up")
        run_ip("addr", "add", f"{LOCAL_IP}/32", "dev", interface)
        run_ip("route", "add", f"{PEER_IP}/32", "dev", interface)

        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as udp:
            udp.settimeout(5)
            udp.bind((str(LOCAL_IP), 0))
            local_port = udp.getsockname()[1]
            request = b"matrixflow-kernel-tun-request"
            udp.sendto(request, (str(PEER_IP), PEER_PORT))

            readable, _, _ = select.select([tun.fd], [], [], 5)
            if not readable:
                raise RuntimeError("kernel did not emit UDP packet to TUN")
            packet = tun.read_packet()
            if len(packet) < 28 or packet[0] >> 4 != 4 or packet[9] != 17:
                raise RuntimeError("TUN emitted an unexpected non-IPv4/UDP packet")
            src = str(ipaddress.IPv4Address(packet[12:16]))
            dst = str(ipaddress.IPv4Address(packet[16:20]))
            ihl = (packet[0] & 0x0F) * 4
            src_port, dst_port, udp_len, _ = struct.unpack("!HHHH", packet[ihl:ihl + 8])
            actual_payload = packet[ihl + 8:ihl + udp_len]
            if (src, dst, dst_port, actual_payload) != (
                str(LOCAL_IP), str(PEER_IP), PEER_PORT, request
            ):
                raise RuntimeError("captured TUN packet did not match the UDP socket send")

            reply = b"matrixflow-kernel-tun-reply"
            tun.write_packet(make_udp_ipv4(
                str(PEER_IP), str(LOCAL_IP), PEER_PORT, local_port, reply
            ))
            received, source = udp.recvfrom(2048)
            if received != reply or source != (str(PEER_IP), PEER_PORT):
                raise RuntimeError("UDP socket did not receive the injected TUN reply")
            print("MVTCP_LIVE_TUN=PASS")
            print(f"interface={interface} mtu=1400")
            print(f"kernel_to_tun=PASS bytes={len(packet)}")
            print(f"tun_to_kernel=PASS bytes={len(reply)}")
            return 0
    except Exception as exc:
        print(f"MVTCP_LIVE_TUN=FAIL: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    finally:
        if tun is not None:
            tun.close()
        if interface:
            subprocess.run(["ip", "link", "delete", "dev", interface],
                           check=False, stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL)


if __name__ == "__main__":
    raise SystemExit(main())

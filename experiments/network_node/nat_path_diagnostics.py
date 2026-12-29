#!/usr/bin/env python3
"""Read-only egress/STUN comparison for MatrixFlow DDNS route selection.

This does not open a listening port, modify DNS, alter a router, or prove
inbound reachability. It compares the public IP seen by independent HTTPS
checkers with the IPv4 server-reflexive UDP address returned by one STUN server.
A matching address is only a DDNS candidate; firewalls, port forwarding and
CGNAT policy still require an external inbound test.
"""
from __future__ import annotations

import argparse
import hashlib
import ipaddress
import json
import secrets
import socket
import struct
import sys
import time
from dataclasses import dataclass

from dynamic_dns import DDNSError, detect_public_ip


STUN_HOST = "stun.l.google.com"
STUN_PORT = 19302
STUN_MAGIC = 0x2112A442
STUN_COOKIE = struct.pack("!I", STUN_MAGIC)


class StunError(RuntimeError):
    pass


@dataclass(frozen=True)
class StunMapping:
    address: str
    port: int
    source: str


def parse_stun_binding_response(data: bytes, transaction_id: bytes) -> StunMapping:
    if len(transaction_id) != 12:
        raise StunError("transaction ID must be 96 bits")
    if len(data) < 20:
        raise StunError("STUN response is truncated")
    message_type, length = struct.unpack("!HH", data[:4])
    if message_type != 0x0101 or data[4:8] != STUN_COOKIE:
        raise StunError("not a STUN Binding Success response")
    if data[8:20] != transaction_id:
        raise StunError("STUN transaction ID mismatch")
    if 20 + length > len(data):
        raise StunError("STUN attribute length exceeds packet size")

    end = 20 + length
    pos = 20
    mapped = None
    while pos + 4 <= end:
        attr_type, attr_len = struct.unpack("!HH", data[pos:pos + 4])
        start = pos + 4
        stop = start + attr_len
        if stop > end:
            raise StunError("STUN attribute is truncated")
        value = data[start:stop]
        if attr_type in (0x0020, 0x0001) and len(value) >= 8:
            family = value[1]
            if family != 0x01 or len(value) < 8:
                pos = start + ((attr_len + 3) & ~3)
                continue
            port = struct.unpack("!H", value[2:4])[0]
            address_bytes = value[4:8]
            if attr_type == 0x0020:
                port ^= (STUN_MAGIC >> 16) & 0xFFFF
                address_bytes = bytes(
                    address_bytes[i] ^ STUN_COOKIE[i] for i in range(4)
                )
            address = socket.inet_ntop(socket.AF_INET, address_bytes)
            mapped = StunMapping(address, port, "xor-mapped" if attr_type == 0x0020 else "mapped")
            if attr_type == 0x0020:
                return mapped
        pos = start + ((attr_len + 3) & ~3)
    if mapped is None:
        raise StunError("no IPv4 XOR-MAPPED-ADDRESS or MAPPED-ADDRESS attribute")
    return mapped


def stun_discover(timeout: float = 8.0) -> tuple[StunMapping, str]:
    if timeout <= 0 or timeout > 60:
        raise StunError("STUN timeout must be in 0..60 seconds")
    try:
        server_ip = socket.gethostbyname(STUN_HOST)
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            sock.bind(("0.0.0.0", 0))
            # UDP connect selects the route and local source interface without
            # performing a network handshake. Read the source only after this;
            # before connect(), getsockname() would merely return 0.0.0.0.
            sock.connect((server_ip, STUN_PORT))
            local_ip = sock.getsockname()[0]
            transaction = secrets.token_bytes(12)
            request = struct.pack("!HH", 0x0001, 0) + STUN_COOKIE + transaction
            sock.settimeout(timeout)
            sock.send(request)
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                sock.settimeout(max(0.1, deadline - time.monotonic()))
                data, peer = sock.recvfrom(2048)
                if peer[0] != server_ip:
                    continue
                try:
                    return parse_stun_binding_response(data, transaction), local_ip
                except StunError:
                    continue
            raise StunError("STUN Binding Success response timed out")
        finally:
            sock.close()
    except (OSError, TimeoutError) as exc:
        raise StunError("STUN discovery failed: " + type(exc).__name__) from None


def _classify_local(address: str) -> str:
    try:
        ip = ipaddress.ip_address(address)
    except ValueError:
        return "unknown"
    if ip.is_unspecified:
        return "unspecified"
    if ip.is_loopback:
        return "loopback"
    if ip.is_link_local:
        return "link_local"
    if ip in ipaddress.ip_network("100.64.0.0/10"):
        return "carrier_grade_nat_shared_space"
    if ip.is_private:
        return "private_lan"
    if ip.is_global:
        return "global"
    return "reserved_or_other"


def _fingerprint(address: str | None) -> str | None:
    if not address:
        return None
    return hashlib.sha256(address.encode("ascii")).hexdigest()[:12]


def diagnose(timeout: float = 8.0) -> dict:
    result = {
        "schema": 1,
        "https_public_ip": "unavailable",
        "https_ip_fingerprint": None,
        "stun": "unavailable",
        "stun_ip_fingerprint": None,
        "stun_port_observed": False,
        "local_udp_source_class": "unknown",
        "https_stun_comparison": "not_available",
        "ddns_reachability_assessment": "not_proven",
        "inbound_probe": "not_performed",
        "notes": [
            "A matching HTTPS and STUN address does not prove inbound reachability.",
            "This single STUN server does not classify NAT type or test port forwarding.",
            "Do not publish an ephemeral GitHub-hosted runner egress IP as a stable DDNS target.",
        ],
    }
    public_ip = None
    try:
        public_ip = detect_public_ip(4)
        result["https_public_ip"] = "consensus"
        result["https_ip_fingerprint"] = _fingerprint(public_ip)
    except DDNSError as exc:
        result["https_public_ip"] = "failed"
        result["https_error"] = str(exc)

    try:
        mapping, local_ip = stun_discover(timeout)
        result["stun"] = "pass"
        result["stun_ip_fingerprint"] = _fingerprint(mapping.address)
        result["stun_port_observed"] = True
        result["local_udp_source_class"] = _classify_local(local_ip)
        if result["https_public_ip"] == "consensus":
            # Do not leak or persist either address; compare only in memory.
            same = public_ip == mapping.address
            result["https_stun_comparison"] = (
                "same_address" if same is True else
                "different_addresses" if same is False else "not_available"
            )
            result["ddns_reachability_assessment"] = (
                "candidate_only" if same is True else "investigate_egress_or_nat"
            )
    except StunError as exc:
        result["stun"] = "failed"
        result["stun_error"] = str(exc)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timeout", type=float, default=8.0)
    parser.add_argument("--pretty", action="store_true")
    args = parser.parse_args(argv)
    try:
        report = diagnose(args.timeout)
        print(json.dumps(report, indent=2 if args.pretty else None, sort_keys=True))
        # Diagnostic inability is a reportable result, not a workflow failure.
        return 0
    except Exception as exc:
        print(json.dumps({"status": "error", "detail": type(exc).__name__}))
        return 0


if __name__ == "__main__":
    raise SystemExit(main())

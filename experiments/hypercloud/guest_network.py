#!/usr/bin/env python3
"""Typed, loopback-only QEMU guest-service networking for HyperCloud VMs.

The only supported network backend is QEMU user-mode networking. Host-side
forwarding is bound explicitly to 127.0.0.1; no TAP, bridge, arbitrary host
interface, or public host listener is accepted.
"""
from __future__ import annotations

import re
import socket

SERVICE_NAME_RE = re.compile(r"^[a-z][a-z0-9-]{0,31}$")
GUEST_SERVICE_PORTS = {"echo": 19391}


class GuestNetworkError(ValueError):
    pass


def validate_network_profile(raw):
    if raw == "none":
        return "none"
    if not isinstance(raw, dict) or set(raw) != {"mode", "services"}:
        raise GuestNetworkError("network profile must contain exactly mode and services")
    if raw["mode"] != "user":
        raise GuestNetworkError("only QEMU user-mode networking is supported")
    services = raw["services"]
    if not isinstance(services, list) or not 1 <= len(services) <= 4:
        raise GuestNetworkError("network services must contain 1..4 entries")
    normalized = []
    host_ports, guest_ports, names = set(), set(), set()
    for item in services:
        if not isinstance(item, dict) or set(item) not in (
            {"name", "guest_port", "host_port"},
            {"name", "guest_port", "host_port", "host_address", "protocol"},
        ):
            raise GuestNetworkError("each service must contain only name, guest_port, host_port and normalized loopback metadata")
        name, guest_port, host_port = item["name"], item["guest_port"], item["host_port"]
        if "host_address" in item and item["host_address"] != "127.0.0.1":
            raise GuestNetworkError("guest service host binding must remain loopback-only")
        if "protocol" in item and item["protocol"] != "tcp":
            raise GuestNetworkError("only TCP guest services are supported")
        if not isinstance(name, str) or not SERVICE_NAME_RE.fullmatch(name) or name not in GUEST_SERVICE_PORTS:
            raise GuestNetworkError("guest service name is not allowlisted")
        if type(guest_port) is not int or guest_port != GUEST_SERVICE_PORTS[name]:
            raise GuestNetworkError("guest service port does not match its allowlisted service")
        if type(host_port) is not int or not 1024 <= host_port <= 65535:
            raise GuestNetworkError("host service port must be an integer in 1024..65535")
        if name in names or guest_port in guest_ports or host_port in host_ports:
            raise GuestNetworkError("guest service names and ports must be unique")
        names.add(name)
        guest_ports.add(guest_port)
        host_ports.add(host_port)
        normalized.append({"name": name, "guest_port": guest_port, "host_port": host_port,
                           "host_address": "127.0.0.1", "protocol": "tcp"})
    return {"mode": "user", "services": normalized}


def qemu_network_args(profile, architecture):
    network = validate_network_profile(profile)
    if network == "none":
        return []
    if architecture not in ("x86_64", "aarch64"):
        raise GuestNetworkError("unsupported guest architecture")
    services = ",".join(
        f"hostfwd=tcp:127.0.0.1:{item['host_port']}-:{item['guest_port']}"
        for item in network["services"]
    )
    device = "virtio-net-pci" if architecture == "x86_64" else "virtio-net-device"
    return ["-netdev", f"user,id=net0,restrict=on,{services}", "-device", f"{device},netdev=net0"]


def reserve_loopback_port():
    """Choose an ephemeral loopback port for a QEMU host-forward endpoint."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]

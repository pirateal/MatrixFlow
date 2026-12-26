#!/usr/bin/env python3
"""Strict, opt-in IPv4/TCP egress policy for one MVTCP site gateway.

The gateway creates a veth between the isolated Bob namespace and the runner
host. Forwarding is default-deny: only one configured destination IP and TCP
port are allowed. All other forwarded traffic across this veth is dropped.
"""
from __future__ import annotations

import ipaddress
import re
import subprocess
import uuid
from pathlib import Path


def tcp_ports(raw_packet: bytes) -> tuple[int, int] | None:
    """Return (source_port, destination_port) for a valid IPv4/TCP packet."""
    if not isinstance(raw_packet, bytes) or len(raw_packet) < 40:
        return None
    if raw_packet[0] >> 4 != 4 or raw_packet[9] != 6:
        return None
    ip_header_len = (raw_packet[0] & 0x0F) * 4
    if ip_header_len < 20 or ip_header_len > 60 or len(raw_packet) < ip_header_len + 20:
        return None
    total_length = int.from_bytes(raw_packet[2:4], "big")
    if total_length != len(raw_packet):
        return None
    # Reject fragmented IPv4 datagrams: later fragments do not carry TCP
    # ports, so they cannot be safely evaluated against a destination-port ACL.
    fragment_field = int.from_bytes(raw_packet[6:8], "big")
    if fragment_field & 0x3FFF:  # MF flag or non-zero fragment offset
        return None
    tcp_header_len = (raw_packet[ip_header_len + 12] >> 4) * 4
    if tcp_header_len < 20 or tcp_header_len > 60 or len(raw_packet) < ip_header_len + tcp_header_len:
        return None
    source_port = int.from_bytes(raw_packet[ip_header_len:ip_header_len + 2], "big")
    destination_port = int.from_bytes(raw_packet[ip_header_len + 2:ip_header_len + 4], "big")
    return source_port, destination_port


def egress_packet_allowed(
    *,
    role: str,
    direction: str,
    source: str | ipaddress.IPv4Address,
    destination: str | ipaddress.IPv4Address,
    protocol: int,
    raw_packet: bytes,
    local_ip: str | ipaddress.IPv4Address,
    peer_ip: str | ipaddress.IPv4Address,
    egress_ip: str | ipaddress.IPv4Address,
    egress_port: int = 443,
) -> bool:
    """Validate one packet against the role-specific, one-destination policy.

    Alice may send only local-IP -> egress-IP TCP packets to the permitted
    destination port. Bob may return only egress-IP -> Alice-IP packets from
    that TCP source port. The relay direction is the inverse at each endpoint.
    """
    try:
        source = ipaddress.ip_address(source)
        destination = ipaddress.ip_address(destination)
        local_ip = ipaddress.ip_address(local_ip)
        peer_ip = ipaddress.ip_address(peer_ip)
        egress_ip = ipaddress.ip_address(egress_ip)
    except ValueError:
        return False
    if any(value.version != 4 for value in (source, destination, local_ip, peer_ip, egress_ip)):
        return False
    if role not in ("client", "echo") or direction not in ("tun", "relay"):
        return False
    if protocol != 6:
        return False
    if len(raw_packet) < 20:
        return False
    raw_source = ipaddress.IPv4Address(raw_packet[12:16])
    raw_destination = ipaddress.IPv4Address(raw_packet[16:20])
    if raw_source != source or raw_destination != destination:
        return False
    ports = tcp_ports(raw_packet)
    if ports is None:
        return False
    source_port, destination_port = ports
    if not 1 <= int(egress_port) <= 65535:
        return False

    if role == "client" and direction == "tun":
        return source == local_ip and destination == egress_ip and destination_port == egress_port
    if role == "client" and direction == "relay":
        return source == egress_ip and destination == local_ip and source_port == egress_port
    if role == "echo" and direction == "relay":
        return source == peer_ip and destination == egress_ip and destination_port == egress_port
    if role == "echo" and direction == "tun":
        return source == egress_ip and destination == peer_ip and source_port == egress_port
    return False


class RestrictedEgressGateway:
    """Install and later remove a single-IP, single-port IPv4 NAT gateway."""

    def __init__(
        self,
        *,
        namespace: str,
        peer_ip: str,
        egress_ip: str,
        egress_port: int = 443,
    ) -> None:
        self.namespace = namespace
        self.peer_ip = str(ipaddress.IPv4Address(peer_ip))
        self.egress_ip = str(ipaddress.IPv4Address(egress_ip))
        self.egress_port = int(egress_port)
        if not 1 <= self.egress_port <= 65535:
            raise ValueError("egress_port must be between 1 and 65535")

        suffix = uuid.uuid4().hex[:6]
        self.host_if = "mvh" + suffix
        self.ns_if = "mvn" + suffix
        # RFC 2544 benchmarking space, kept on a dedicated host/namespace veth.
        octet = uuid.uuid4().bytes[0]
        self.subnet = ipaddress.IPv4Network(f"198.18.{octet}.0/30")
        self.host_ip = str(self.subnet.network_address + 1)
        self.ns_ip = str(self.subnet.network_address + 2)
        self.wan_if: str | None = None
        self.old_ip_forward: str | None = None
        self.installed_rules: list[tuple[str, list[str]]] = []
        self.route_installed = False
        self.link_created = False
        self.active = False

    @staticmethod
    def _run(command: list[str], *, check: bool = True) -> subprocess.CompletedProcess:
        return subprocess.run(command, check=check, capture_output=True, text=True)

    def _ns(self, *command: str) -> subprocess.CompletedProcess:
        return self._run(["ip", "netns", "exec", self.namespace, *command])

    def _find_wan_interface(self) -> str:
        result = self._run(["ip", "-4", "route", "get", self.egress_ip])
        match = re.search(r"\bdev\s+(\S+)", result.stdout)
        if not match:
            raise RuntimeError(f"Could not identify host egress interface: {result.stdout.strip()}")
        return match.group(1)

    def _install_iptables_rule(self, table: str, chain: str, rule: list[str], position: int | None = None) -> None:
        insert = ["iptables", "-w"]
        if table != "filter":
            insert += ["-t", table]
        insert += ["-I", chain]
        if position is not None:
            insert += [str(position)]
        insert += rule
        self._run(insert)

        delete = ["iptables", "-w"]
        if table != "filter":
            delete += ["-t", table]
        delete += ["-D", chain] + rule
        self.installed_rules.append((table, delete))

    def setup(self) -> "RestrictedEgressGateway":
        if self.active:
            return self
        try:
            return self._setup_impl()
        except Exception:
            # Roll back any host sysctl, veth, route, or firewall rules already
            # installed before propagating the original setup error.
            self.close()
            raise

    def _setup_impl(self) -> "RestrictedEgressGateway":
        self.wan_if = self._find_wan_interface()
        self.old_ip_forward = Path("/proc/sys/net/ipv4/ip_forward").read_text(encoding="ascii").strip()

        self._run(["sysctl", "-w", "net.ipv4.ip_forward=1"])
        self._ns("sysctl", "-w", "net.ipv4.ip_forward=1")
        self._run(["ip", "link", "add", self.host_if, "type", "veth", "peer", "name", self.ns_if])
        self.link_created = True
        self._run(["ip", "link", "set", self.ns_if, "netns", self.namespace])

        self._run(["ip", "addr", "add", self.host_ip + "/30", "dev", self.host_if])
        self._run(["ip", "link", "set", "dev", self.host_if, "mtu", "1300", "up"])
        self._ns("ip", "addr", "add", self.ns_ip + "/30", "dev", self.ns_if)
        self._ns("ip", "link", "set", "dev", self.ns_if, "mtu", "1300", "up")
        # Keep this veth strictly IPv4-only: the overlay ACL and NAT rules
        # intentionally authorize one IPv4 destination and TCP port.
        self._run(["sysctl", "-w", f"net.ipv6.conf.{self.host_if}.disable_ipv6=1"])
        self._ns("sysctl", "-w", f"net.ipv6.conf.{self.ns_if}.disable_ipv6=1")
        self._ns("ip", "route", "add", "default", "via", self.host_ip, "dev", self.ns_if)

        # Return packets are routed from the host back into Bob's namespace,
        # then Bob's existing peer /32 route sends them through the MVTCP TUN.
        self._run(["ip", "route", "add", self.peer_ip + "/32", "via", self.ns_ip, "dev", self.host_if])
        self.route_installed = True

        self._run(["sysctl", "-w", f"net.ipv4.conf.{self.host_if}.rp_filter=0"])
        self._ns("sysctl", "-w", f"net.ipv4.conf.{self.ns_if}.rp_filter=0")

        allow_out = [
            "-i", self.host_if, "-o", self.wan_if,
            "-s", self.peer_ip + "/32", "-d", self.egress_ip + "/32",
            "-p", "tcp", "--dport", str(self.egress_port),
            "-m", "conntrack", "--ctstate", "NEW,ESTABLISHED,RELATED",
            "-m", "comment", "--comment", "MVTCP-EGRESS-ALLOW-OUT",
            "-j", "ACCEPT",
        ]
        allow_return = [
            "-i", self.wan_if, "-o", self.host_if,
            "-s", self.egress_ip + "/32", "-d", self.peer_ip + "/32",
            "-p", "tcp", "--sport", str(self.egress_port),
            "-m", "conntrack", "--ctstate", "ESTABLISHED,RELATED",
            "-m", "comment", "--comment", "MVTCP-EGRESS-ALLOW-RETURN",
            "-j", "ACCEPT",
        ]
        drop_out = [
            "-i", self.host_if,
            "-m", "comment", "--comment", "MVTCP-EGRESS-DROP-OTHER-OUT",
            "-j", "DROP",
        ]
        drop_return = [
            "-o", self.host_if,
            "-m", "comment", "--comment", "MVTCP-EGRESS-DROP-OTHER-IN",
            "-j", "DROP",
        ]
        drop_host_input = [
            "-i", self.host_if,
            "-m", "comment", "--comment", "MVTCP-EGRESS-DROP-HOST-INPUT",
            "-j", "DROP",
        ]
        # The two explicit allows precede broad veth ingress/egress drops.
        # Traffic from this namespace to host-local services is also denied.
        self._install_iptables_rule("filter", "FORWARD", allow_out, 1)
        self._install_iptables_rule("filter", "FORWARD", allow_return, 2)
        self._install_iptables_rule("filter", "FORWARD", drop_out, 3)
        self._install_iptables_rule("filter", "FORWARD", drop_return, 4)
        self._install_iptables_rule("filter", "INPUT", drop_host_input, 1)
        snat = [
            "-o", self.wan_if, "-s", self.peer_ip + "/32", "-d", self.egress_ip + "/32",
            "-p", "tcp", "--dport", str(self.egress_port),
            "-m", "comment", "--comment", "MVTCP-EGRESS-SNAT",
            "-j", "MASQUERADE",
        ]
        self._install_iptables_rule("nat", "POSTROUTING", snat, 1)

        self.active = True
        print(
            "MVTCP_EGRESS_GATEWAY_READY "
            f"target={self.egress_ip}:{self.egress_port} "
            f"wan_if={self.wan_if} veth={self.host_if}/{self.ns_if}",
            flush=True,
        )
        print("MVTCP_EGRESS_POLICY=DEFAULT_DENY", flush=True)
        return self

    def close(self) -> None:
        for _table, delete_command in reversed(self.installed_rules):
            self._run(delete_command, check=False)
        self.installed_rules.clear()
        if self.route_installed:
            self._run(["ip", "route", "del", self.peer_ip + "/32", "via", self.ns_ip, "dev", self.host_if], check=False)
            self.route_installed = False
        if self.link_created:
            self._run(["ip", "link", "del", self.host_if], check=False)
            self.link_created = False
        if self.old_ip_forward is not None:
            self._run(["sysctl", "-w", "net.ipv4.ip_forward=" + self.old_ip_forward], check=False)
        self.active = False
        print("MVTCP_EGRESS_GATEWAY_CLEANUP=PASS", flush=True)

    def __enter__(self) -> "RestrictedEgressGateway":
        return self.setup()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

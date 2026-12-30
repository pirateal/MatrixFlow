#!/usr/bin/env python3
"""Apply a MatrixFlow FabricRegistry snapshot to a Linux WireGuard hub.

The WireGuard kernel module carries encrypted IP packets. MatrixFlow supplies
the peer allow-list and overlay routes. This module never creates keys and
never opens an ingress port; the host firewall and reachable endpoint remain
deployment responsibilities.
"""
from __future__ import annotations

import argparse
import ipaddress
import json
import re
import subprocess
from dataclasses import dataclass
from typing import Callable, Sequence

NETWORK = ipaddress.ip_network("10.240.0.0/24")
NODE_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
INTERFACE = re.compile(r"^[A-Za-z0-9_.-]{1,15}$")


class ReconcileError(ValueError):
    pass


@dataclass(frozen=True)
class Peer:
    node_id: str
    public_key: str
    overlay_ip: str
    role: str


class WireGuardReconciler:
    """Idempotently reconcile the live peer set and overlay route."""

    def __init__(self, interface: str = "wg0",
                 runner: Callable[..., subprocess.CompletedProcess] = subprocess.run):
        if not INTERFACE.fullmatch(interface):
            raise ReconcileError("invalid WireGuard interface name")
        self.interface = interface
        self.runner = runner

    @staticmethod
    def validate_snapshot(snapshot: dict) -> list[Peer]:
        if not isinstance(snapshot, dict) or type(snapshot.get("generation")) is not int:
            raise ReconcileError("snapshot must contain an integer generation")
        nodes = snapshot.get("nodes")
        if not isinstance(nodes, list):
            raise ReconcileError("snapshot nodes must be a list")
        peers = []
        seen_ids, seen_keys, seen_ips = set(), set(), set()
        for node in nodes:
            if not isinstance(node, dict) or node.get("active") is not True:
                continue
            node_id = node.get("node_id")
            if not isinstance(node_id, str) or not NODE_ID.fullmatch(node_id):
                raise ReconcileError("invalid node identity in registry snapshot")
            if node.get("role") not in ("primary", "standby"):
                raise ReconcileError("invalid worker role")
            key = node.get("public_key")
            try:
                import base64
                decoded = base64.b64decode(key, validate=True)
            except Exception as exc:
                raise ReconcileError("invalid WireGuard public key") from exc
            if len(decoded) != 32:
                raise ReconcileError("WireGuard public key must decode to 32 bytes")
            try:
                address = ipaddress.ip_interface(str(node.get("overlay_ip")) + "/32").ip
            except ValueError as exc:
                raise ReconcileError("invalid overlay IP") from exc
            if address not in NETWORK or address == ipaddress.ip_address("10.240.0.1"):
                raise ReconcileError("overlay IP is outside the worker address pool")
            if node_id in seen_ids or key in seen_keys or str(address) in seen_ips:
                raise ReconcileError("duplicate worker identity, key, or overlay IP")
            seen_ids.add(node_id); seen_keys.add(key); seen_ips.add(str(address))
            peers.append(Peer(node_id, key, str(address), node["role"]))
        return peers

    def _run(self, args: Sequence[str], *, capture: bool = False):
        try:
            return self.runner(list(args), check=True, text=True,
                               stdout=subprocess.PIPE if capture else subprocess.DEVNULL,
                               stderr=subprocess.PIPE)
        except subprocess.CalledProcessError as exc:
            detail = (exc.stderr or "").strip()[:400]
            raise ReconcileError(
                f"command failed ({exc.returncode}): {' '.join(args)}"
                + (f": {detail}" if detail else "")
            ) from exc

    def reconcile(self, snapshot: dict, *, include_standby: bool = False) -> dict:
        peers = self.validate_snapshot(snapshot)
        desired = {p.public_key: p for p in peers
                   if include_standby or p.role == "primary"}
        current_result = self._run(["wg", "show", self.interface, "peers"], capture=True)
        current = {line.strip() for line in current_result.stdout.splitlines() if line.strip()}
        removed = sorted(current - set(desired))
        added_or_updated = sorted(desired)
        for key in removed:
            self._run(["wg", "set", self.interface, "peer", key, "remove"])
        for key in added_or_updated:
            peer = desired[key]
            self._run(["wg", "set", self.interface, "peer", key,
                       "allowed-ips", peer.overlay_ip + "/32"])
        # An address configured as /24 already creates a connected route.
        # Preserve it when correct; replace only a missing or misdirected route.
        route = self._run(["ip", "route", "show", "exact", str(NETWORK)], capture=True)
        route_lines = [line.split() for line in route.stdout.splitlines() if line.strip()]
        route_is_correct = any(
            len(parts) >= 3 and parts[1] == "dev" and parts[2] == self.interface
            for parts in route_lines
        )
        if not route_is_correct:
            self._run(["ip", "route", "replace", str(NETWORK), "dev", self.interface])
        self._run(["sysctl", "-q", "-w", "net.ipv4.ip_forward=1"])
        return {
            "generation": snapshot["generation"],
            "interface": self.interface,
            "desired_peer_count": len(desired),
            "added_or_updated_peer_count": len(added_or_updated),
            "removed_peer_count": len(removed),
            "included_standby": include_standby,
            "overlay_route": str(NETWORK),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", required=True, help="JSON output from FabricRegistry.snapshot()")
    parser.add_argument("--interface", default="wg0")
    parser.add_argument("--include-standby", action="store_true")
    parser.add_argument("--dry-run", action="store_true",
                        help="validate and print intended peers without changing the host")
    args = parser.parse_args()
    with open(args.snapshot, encoding="utf-8") as stream:
        snapshot = json.load(stream)
    if args.dry_run:
        peers = WireGuardReconciler.validate_snapshot(snapshot)
        selected = [p for p in peers if args.include_standby or p.role == "primary"]
        print(json.dumps({"generation": snapshot["generation"], "interface": args.interface,
                          "peer_count": len(selected),
                          "peers": [{"node_id": p.node_id, "overlay_ip": p.overlay_ip,
                                     "role": p.role} for p in selected]}, indent=2))
        return
    result = WireGuardReconciler(args.interface).reconcile(
        snapshot, include_standby=args.include_standby)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()

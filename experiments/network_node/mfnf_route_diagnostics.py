"""Offline, privacy-preserving route and connection-failure diagnostics.

Parses supplied diagnostic text only; it never opens sockets or probes hosts.
"""
from __future__ import annotations
import ipaddress
from dataclasses import asdict, dataclass
from typing import Optional

@dataclass(frozen=True)
class RouteEvidence:
    destination_scope: str
    route_present: bool
    interface_present: bool
    gateway_scope: str
    source_scope: str
    def safe_dict(self) -> dict[str, object]:
        return asdict(self)

def address_scope(value: Optional[str]) -> str:
    if not value:
        return "unknown"
    try:
        ip = ipaddress.ip_address(value.split("%", 1)[0])
    except ValueError:
        return "invalid"
    if ip.is_loopback: return "loopback"
    if ip.is_link_local: return "link_local"
    if ip.is_private: return "private"
    if ip.is_global: return "global"
    if ip.is_multicast: return "multicast"
    if ip.is_unspecified: return "unspecified"
    return "reserved"

def parse_ip_route_get(output: str, destination: str) -> RouteEvidence:
    dest_scope = address_scope(destination)
    text = output.strip()
    if not text or "unreachable" in text.lower() or "prohibit" in text.lower():
        return RouteEvidence(dest_scope, False, False, "unknown", "unknown")
    tokens = text.split()
    found = {}
    for key in ("dev", "via", "src"):
        if key in tokens:
            idx = tokens.index(key)
            if idx + 1 < len(tokens):
                found[key] = tokens[idx + 1]
    return RouteEvidence(
        dest_scope, True, bool(found.get("dev")),
        address_scope(found.get("via")), address_scope(found.get("src"))
    )

def classify_connection_failure(error_text: str) -> str:
    value = error_text.lower()
    if any(x in value for x in ("name or service not known", "temporary failure in name resolution", "getaddrinfo failed", "nodename nor servname")):
        return "dns_resolution"
    if "network is unreachable" in value or "no route to host" in value:
        return "no_route"
    if "connection refused" in value:
        return "active_reject"
    if "timed out" in value or "timeout" in value:
        return "timeout_or_filtered"
    if "permission denied" in value or "operation not permitted" in value:
        return "local_policy_or_permission"
    if "address family" in value or "protocol family" in value:
        return "address_family_mismatch"
    return "other_or_unclassified"

def safe_diagnostic(route: RouteEvidence, error_text: str) -> dict[str, object]:
    return {
        "route": route.safe_dict(),
        "failure_category": classify_connection_failure(error_text),
        "raw_addresses_retained": False,
        "raw_error_retained": False,
    }

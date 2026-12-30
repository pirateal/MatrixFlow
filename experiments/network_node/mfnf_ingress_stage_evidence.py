"""Offline classifier for staged reverse-tunnel ingress diagnostics.

This module never performs DNS, socket, tunnel, or controller operations. It
classifies boolean observations collected elsewhere and deliberately avoids
retaining hostnames, addresses, URLs, tokens, or raw error strings.
"""
from __future__ import annotations

REQUIRED = (
    "tunnel_process_started",
    "hostname_published",
    "system_dns_resolved",
    "doh_resolved",
    "tcp_443_reachable",
    "controller_record_published",
)


def classify_ingress_stage(evidence: dict) -> dict:
    if not isinstance(evidence, dict):
        raise TypeError("evidence must be a dictionary")
    if set(evidence) != set(REQUIRED):
        raise ValueError("evidence must contain exactly the six stage booleans")
    if any(type(evidence[key]) is not bool for key in REQUIRED):
        raise ValueError("stage observations must be booleans")

    if not evidence["tunnel_process_started"]:
        stage, reason = "tunnel_start", "tunnel_process_not_started"
    elif not evidence["hostname_published"]:
        stage, reason = "hostname_publication", "temporary_hostname_not_published"
    elif not (evidence["system_dns_resolved"] or evidence["doh_resolved"]):
        stage, reason = "dns_resolution", "hostname_not_resolved_by_system_or_doh"
    elif not evidence["tcp_443_reachable"]:
        stage, reason = "ingress_reachability", "hostname_resolved_but_tcp_443_unreachable"
    elif not evidence["controller_record_published"]:
        stage, reason = "controller_publication", "ingress_reachable_but_controller_record_missing"
    else:
        stage, reason = "worker_discovery", "controller_record_ready_for_worker_discovery"

    return {
        "schema": "mfnf.ingress-stage-evidence.v1",
        "last_completed_stage": _last_completed(evidence),
        "next_stage": stage,
        "reason": reason,
        "system_dns": evidence["system_dns_resolved"],
        "doh_dns": evidence["doh_resolved"],
        "tcp_443": evidence["tcp_443_reachable"],
        "controller_record": evidence["controller_record_published"],
        "qualified_direct_connectivity": False,
        "qualified_overlay": False,
    }


def _last_completed(evidence: dict) -> str:
    if evidence["controller_record_published"]:
        return "controller_publication"
    if evidence["tcp_443_reachable"]:
        return "ingress_reachability"
    if evidence["system_dns_resolved"] or evidence["doh_resolved"]:
        return "dns_resolution"
    if evidence["hostname_published"]:
        return "hostname_publication"
    if evidence["tunnel_process_started"]:
        return "tunnel_start"
    return "none"

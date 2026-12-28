"""Evidence gate for MatrixFlow transport qualification.

This module classifies observed reports; it never probes or opens a network.
A route is qualified only from explicit, independently recorded test results.
"""
from __future__ import annotations

from typing import Any


VALID_PATHS = {"direct_tcp", "authenticated_overlay", "relay", "artifact"}


def qualify_transport(report: dict[str, Any]) -> dict[str, Any]:
    """Return a conservative qualification and machine-readable reasons."""
    if not isinstance(report, dict):
        raise TypeError("transport report must be an object")

    path = report.get("path")
    if path not in VALID_PATHS:
        return {
            "qualification": "unqualified",
            "direct_connectivity": False,
            "reasons": ["unknown_transport_path"],
        }

    reasons: list[str] = []
    if path == "artifact":
        return {
            "qualification": "artifact_handoff_only",
            "direct_connectivity": False,
            "reasons": ["artifact_storage_is_not_a_live_data_plane"],
        }

    required_true = (
        "authenticated", "encrypted", "a_to_b", "b_to_a",
        "full_duplex", "sha256_verified",
    )
    for field in required_true:
        if report.get(field) is not True:
            reasons.append(f"missing_or_failed:{field}")

    for field in ("bytes_a_to_b", "bytes_b_to_a"):
        value = report.get(field)
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            reasons.append(f"missing_or_invalid:{field}")

    if reasons:
        return {
            "qualification": "unqualified",
            "direct_connectivity": False,
            "reasons": reasons,
        }

    if path == "direct_tcp":
        return {
            "qualification": "direct_tcp_bidirectional",
            "direct_connectivity": True,
            "reasons": [],
        }

    return {
        "qualification": "authenticated_relayed_bidirectional",
        "direct_connectivity": False,
        "reasons": ["traffic_used_an_intermediary"],
    }

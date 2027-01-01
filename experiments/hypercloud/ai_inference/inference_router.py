"""Stateless placement for ready model replicas over live Hypercloud telemetry.

Replica records are observations supplied by the existing control plane. This
module owns no worker registry, lease table, network route, or durable state.
"""
from __future__ import annotations

from typing import Any, Iterable, Mapping

from .model_manifest import validate_manifest


class NoReplicaAvailable(RuntimeError):
    """No healthy, compatible model replica can currently accept the request."""


def select_replica(
    manifest: Mapping[str, Any],
    replicas: Iterable[Mapping[str, Any]],
    *,
    required_architecture: str | None = None,
) -> dict[str, Any]:
    """Choose the least-loaded compatible ready replica deterministically.

    Each replica observation must contain worker_id, model_id, model_sha256,
    runtime, runtime_version, architecture, state, free_memory_bytes,
    active_requests and max_concurrency. Optional decode_tokens_per_second is
    used only as a tie-breaker; it never overrides health or capacity checks.
    """
    model = validate_manifest(manifest)
    if required_architecture is not None and required_architecture not in model["architectures"]:
        raise ValueError("requested architecture is not supported by this model manifest")

    eligible = []
    for replica in replicas:
        if not isinstance(replica, Mapping):
            continue
        if replica.get("state") != "ready":
            continue
        if replica.get("model_id") != model["model_id"]:
            continue
        if replica.get("model_sha256") != model["sha256"]:
            continue
        if replica.get("runtime") != model["runtime"]:
            continue
        if replica.get("runtime_version") != model["runtime_version"]:
            continue
        architecture = replica.get("architecture")
        if architecture not in model["architectures"]:
            continue
        if required_architecture and architecture != required_architecture:
            continue

        free_memory = replica.get("free_memory_bytes")
        active = replica.get("active_requests")
        maximum = replica.get("max_concurrency")
        if any(isinstance(v, bool) or not isinstance(v, int) for v in
               (free_memory, active, maximum)):
            continue
        if free_memory < model["memory_bytes"] or active < 0 or maximum < 1 or active >= maximum:
            continue
        worker_id = replica.get("worker_id")
        if not isinstance(worker_id, str) or not worker_id:
            continue
        rate = replica.get("decode_tokens_per_second", 0.0)
        if isinstance(rate, bool) or not isinstance(rate, (int, float)) or rate < 0:
            rate = 0.0

        eligible.append({
            "worker_id": worker_id,
            "model_id": model["model_id"],
            "model_sha256": model["sha256"],
            "runtime": model["runtime"],
            "runtime_version": model["runtime_version"],
            "architecture": architecture,
            "active_requests": active,
            "max_concurrency": maximum,
            "free_memory_bytes": free_memory,
            "decode_tokens_per_second": float(rate),
            "load_ratio": active / maximum,
        })

    if not eligible:
        raise NoReplicaAvailable("no ready replica satisfies model, runtime, memory and capacity requirements")

    eligible.sort(key=lambda item: (
        item["load_ratio"],
        -item["decode_tokens_per_second"],
        item["worker_id"],
    ))
    return eligible[0]

#!/usr/bin/env python3
"""Aggregate guest-visible MatrixFlow worker inventory into a swarm resource view.

This is an accounting/read-model layer, not a shared-memory implementation.
Physical RAM and CPU capacity remain on their owning workers.
"""
from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Any

from pool_manager import HardwarePool


def _nonnegative_int(value: Any) -> int:
    if type(value) is int and value >= 0:
        return value
    return 0


def _inventory_numbers(worker: dict[str, Any]) -> dict[str, Any]:
    inventory = worker.get("inventory")
    if not isinstance(inventory, dict):
        inventory = {}
    cpu = inventory.get("cpu") if isinstance(inventory.get("cpu"), dict) else {}
    memory = inventory.get("memory") if isinstance(inventory.get("memory"), dict) else {}
    storage = inventory.get("storage") if isinstance(inventory.get("storage"), dict) else {}
    return {
        "architecture": str(cpu.get("architecture") or worker.get("architecture") or "unknown"),
        "logical_cpus": _nonnegative_int(cpu.get("logical_cpus")),
        "memory_total_bytes": _nonnegative_int(memory.get("memtotal_bytes")),
        "memory_available_bytes": _nonnegative_int(memory.get("memavailable_bytes")),
        "root_storage_total_bytes": _nonnegative_int(storage.get("root_total_bytes")),
        "root_storage_free_bytes": _nonnegative_int(storage.get("root_free_bytes")),
        "cache": cpu.get("cache") if isinstance(cpu.get("cache"), list) else [],
    }


def aggregate_resources(snapshot: dict[str, Any]) -> dict[str, Any]:
    """Build a deterministic swarm-wide resource view from HardwarePool.snapshot()."""
    workers = snapshot.get("workers", [])
    if not isinstance(workers, list):
        raise ValueError("snapshot.workers must be a list")

    online = [w for w in workers if isinstance(w, dict) and w.get("status") == "online"]
    active = [w for w in online if w.get("role") == "active"]
    standby = [w for w in online if w.get("role") == "standby"]
    offline = [w for w in workers if isinstance(w, dict) and w.get("status") != "online"]

    def sum_field(items: list[dict[str, Any]], field: str) -> int:
        return sum(_inventory_numbers(w)[field] for w in items)

    architectures: dict[str, dict[str, int]] = defaultdict(
        lambda: {"workers": 0, "logical_cpus": 0, "memory_total_bytes": 0,
                 "memory_available_bytes": 0})
    cache_domains: dict[str, dict[str, int]] = defaultdict(
        lambda: {"domains": 0, "reported_capacity_bytes": 0})
    worker_rows = []

    for worker in sorted((w for w in workers if isinstance(w, dict)),
                         key=lambda w: str(w.get("worker_id", ""))):
        values = _inventory_numbers(worker)
        arch = values["architecture"]
        if worker.get("status") == "online":
            group = architectures[arch]
            group["workers"] += 1
            group["logical_cpus"] += values["logical_cpus"]
            group["memory_total_bytes"] += values["memory_total_bytes"]
            group["memory_available_bytes"] += values["memory_available_bytes"]
            for cache in values["cache"]:
                if not isinstance(cache, dict):
                    continue
                level = cache.get("level")
                kind = str(cache.get("type") or "unknown").lower().replace(" ", "_")
                size = _nonnegative_int(cache.get("size_bytes"))
                if level is None or not size:
                    continue
                key = f"L{level}_{kind}"
                cache_domains[key]["domains"] += 1
                cache_domains[key]["reported_capacity_bytes"] += size
        worker_rows.append({
            "worker_id": str(worker.get("worker_id", "unknown")),
            "status": str(worker.get("status", "unknown")),
            "role": str(worker.get("role", "unknown")),
            "architecture": arch,
            "logical_cpus": values["logical_cpus"],
            "memory_total_bytes": values["memory_total_bytes"],
            "memory_available_bytes": values["memory_available_bytes"],
            "root_storage_total_bytes": values["root_storage_total_bytes"],
            "root_storage_free_bytes": values["root_storage_free_bytes"],
        })

    pool = snapshot.get("pool", {}) if isinstance(snapshot.get("pool"), dict) else {}
    return {
        "schema_version": 1,
        "resource_model": "distributed_per_worker",
        "workers": {
            "registered": len(workers),
            "online": len(online),
            "active_online": len(active),
            "standby_online": len(standby),
            "offline_or_unavailable": len(offline),
            "active_capacity": _nonnegative_int(pool.get("active_capacity")),
            "standby_capacity": _nonnegative_int(pool.get("standby_capacity")),
        },
        "online_capacity": {
            "logical_cpus": sum_field(online, "logical_cpus"),
            "memory_total_bytes": sum_field(online, "memory_total_bytes"),
            "memory_available_bytes": sum_field(online, "memory_available_bytes"),
            "root_storage_total_bytes": sum_field(online, "root_storage_total_bytes"),
            "root_storage_free_bytes": sum_field(online, "root_storage_free_bytes"),
        },
        "active_capacity": {
            "logical_cpus": sum_field(active, "logical_cpus"),
            "memory_total_bytes": sum_field(active, "memory_total_bytes"),
            "memory_available_bytes": sum_field(active, "memory_available_bytes"),
        },
        "architectures": {key: architectures[key] for key in sorted(architectures)},
        "cache_domains": {key: cache_domains[key] for key in sorted(cache_domains)},
        "tasks": snapshot.get("tasks", {}),
        "worker_inventory": worker_rows,
        "accounting_notes": [
            "CPU and RAM totals are sums of guest-visible per-worker inventory, not one local Linux machine.",
            "Remote RAM is not a coherent shared address space; applications must explicitly place and transfer data.",
            "Cache capacities are reported per worker/cache domain and are not usable as one pooled cache.",
            "Offline workers are excluded from online capacity totals.",
            "GitHub-hosted runner inventory describes the guest allocation and may not reveal all host hardware.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", default=os.getenv("MATRIXFLOW_POOL_DB", "matrixflow-pool.sqlite3"))
    parser.add_argument("--active-capacity", type=int, default=4)
    parser.add_argument("--standby-capacity", type=int, default=4)
    args = parser.parse_args()
    pool = HardwarePool(Path(args.db), args.active_capacity, args.standby_capacity)
    print(json.dumps(aggregate_resources(pool.snapshot()), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

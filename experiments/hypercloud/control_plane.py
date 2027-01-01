#!/usr/bin/env python3
"""Thin Hypercloud control-plane facade over the existing MatrixFlow HardwarePool.

This module deliberately owns no second worker registry or task state machine.
Authentication and transport remain the responsibility of pool_fabric and the
existing routed-device/MuxTunnel adapters.
"""
from __future__ import annotations

import re
import sys
import time
from pathlib import Path
from typing import Any

_EXPERIMENTS_DIR = str(Path(__file__).resolve().parents[1])
if _EXPERIMENTS_DIR not in sys.path:
    sys.path.insert(0, _EXPERIMENTS_DIR)

from hardware_pool.pool_manager import HardwarePool
from hardware_pool.elastic_scaler import ElasticScaler

SCHEMA_VERSION = 1
SERVICE_CATALOG = {
    "compute.fp4.vector_add": {
        "capability": "fp4.vector_add",
        "protocol_version": 1,
        "description": "Element-wise addition of FP4 values modulo 16.",
    },
    "system.inspect": {
        "capability": "system.inspect",
        "protocol_version": 1,
        "description": "Return bounded guest-visible worker inventory.",
    },
    "compute.fp4.vector": {
        "capability": "compute.fp4_vector", "protocol_version": 1,
        "description": "Large deterministic FP4 add and XOR vector workloads.",
    },
    "compute.fp8.vector": {
        "capability": "compute.fp8_vector", "protocol_version": 1,
        "description": "Deterministic eight-bit byte-cell add and XOR comparison workload.",
    },
    "compute.matrix.int32": {
        "capability": "compute.int32_gemm", "protocol_version": 1,
        "description": "Deterministic signed INT32 matrix multiplication.",
    },
    "compute.mandelbrot.tile": {
        "capability": "compute.mandelbrot_tile", "protocol_version": 1,
        "description": "Independent deterministic Mandelbrot image tiles.",
    },
    "compute.sha256": {
        "capability": "compute.sha256", "protocol_version": 1,
        "description": "Bounded streaming SHA-256 workloads up to 64 MiB.",
    },
    "compute.memory.scan": {
        "capability": "compute.memory_scan", "protocol_version": 1,
        "description": "Cache-line-stride working-set scans up to 64 MiB.",
    },
    "compute.prime.sieve": {
        "capability": "compute.prime_sieve", "protocol_version": 1,
        "description": "CPU-bound prime sieves up to five million.",
    },
    "compute.sort": {
        "capability": "compute.sort", "protocol_version": 1,
        "description": "Deterministic integer sorting up to 500,000 elements.",
    },
    "compute.monte_carlo": {
        "capability": "compute.monte_carlo", "protocol_version": 1,
        "description": "Deterministic Monte Carlo sampling up to five million points.",
    },
    "compute.truth_table": {
        "capability": "compute.truth_table", "protocol_version": 1,
        "description": "FP4 Boolean truth-table evaluation for all 16 functions.",
    },
    "compute.cache.layout": {
        "capability": "compute.cache_layout", "protocol_version": 1,
        "description": "Bounded working-set traversal comparisons: linear, tiled and cache-line-interleaved.",
    },
    "compute.cellular.lattice": {
        "capability": "compute.cellular_lattice", "protocol_version": 1,
        "description": "Deterministic bounded two-dimensional Conway Life lattice evolution.",
    },
}
_TASK_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")


class HypercloudError(RuntimeError):
    """Base error for Hypercloud facade operations."""


class HypercloudControlPlane:
    """Expose stable node, service and task operations over HardwarePool."""

    def __init__(self, pool: HardwarePool, elastic_scaler: ElasticScaler | None = None):
        if not isinstance(pool, HardwarePool):
            raise TypeError("pool must be an existing HardwarePool instance")
        self.pool = pool
        self.elastic_scaler = elastic_scaler or ElasticScaler(pool)

    def nodes_list(self) -> dict[str, Any]:
        snapshot = self.pool.snapshot()
        nodes = []
        for worker in snapshot["workers"]:
            nodes.append({
                "node_id": worker["worker_id"],
                "status": worker["status"],
                "role": worker["role"],
                "architecture": worker["architecture"],
                "capabilities": list(worker["capabilities"]),
                "inventory": worker["inventory"],
                "last_seen": worker["last_seen"],
                "generation": None,
            })
        return {"schema_version": SCHEMA_VERSION, "nodes": nodes,
                "capacity": snapshot["pool"]}

    def services_list(self) -> dict[str, Any]:
        snapshot = self.pool.snapshot()
        advertised = {cap for node in snapshot["workers"] if node["status"] == "online"
                      for cap in node["capabilities"]}
        services = []
        for name, spec in sorted(SERVICE_CATALOG.items()):
            capable = [node["worker_id"] for node in snapshot["workers"]
                       if node["status"] == "online" and spec["capability"] in node["capabilities"]]
            services.append({
                "service": name,
                "capability": spec["capability"],
                "protocol_version": spec["protocol_version"],
                "description": spec["description"],
                "ready_nodes": capable,
                "available": bool(capable),
            })
        return {"schema_version": SCHEMA_VERSION, "services": services,
                "unmapped_capabilities": sorted(advertised - {
                    item["capability"] for item in SERVICE_CATALOG.values()
                })}

    def task_submit(self, service: str, payload: dict, requirements: dict | None = None,
                    task_id: str | None = None, max_attempts: int = 3) -> dict[str, Any]:
        if service not in SERVICE_CATALOG:
            raise PermissionError("service is not in the Hypercloud service catalog")
        if not isinstance(payload, dict):
            raise ValueError("payload must be an object")
        task_id = task_id or f"hc-{int(time.time() * 1000)}"
        if not isinstance(task_id, str) or not _TASK_ID.fullmatch(task_id):
            raise ValueError("invalid task_id")
        spec = SERVICE_CATALOG[service]
        task = self.pool.submit(task_id, spec["capability"], payload,
                                requirements=requirements, max_attempts=max_attempts)
        elastic = self.elastic_scaler.evaluate()
        return {"schema_version": SCHEMA_VERSION, "service": service,
                "task": task, "elastic": elastic}

    def task_status(self, task_id: str) -> dict[str, Any]:
        if not isinstance(task_id, str) or not _TASK_ID.fullmatch(task_id):
            raise ValueError("invalid task_id")
        task = self.pool.task(task_id)
        service = next((name for name, spec in SERVICE_CATALOG.items()
                        if spec["capability"] == task["capability"]), None)
        if service is None:
            raise HypercloudError("task capability is not mapped to a public service")
        return {"schema_version": SCHEMA_VERSION, "service": service, "task": task}

    def elastic_status(self) -> dict[str, Any]:
        """Return current elastic worker-pool state without applying policy."""
        return self.elastic_scaler.status()

    def elastic_reconcile(self) -> dict[str, Any]:
        """Run one demand/idle policy step; safe to call from a supervisor loop."""
        return self.elastic_scaler.evaluate()

    def status_snapshot(self) -> dict[str, Any]:
        pool = self.pool.snapshot()
        return {
            "schema_version": SCHEMA_VERSION,
            "observed_unix_time": time.time(),
            "nodes": self.nodes_list(),
            "services": self.services_list(),
            "tasks": pool["tasks"],
            "elastic": self.elastic_scaler.status(),
            "recent_events": pool["recent_events"],
        }

# HyperCloud compute-campaign trigger: distributed CPU workload qualification.

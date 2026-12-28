#!/usr/bin/env python3
"""MatrixFlow MHRF control-plane primitives (v0.1).

This module is deliberately transport-independent: it tracks authenticated node
records supplied by a future TLS/API adapter and selects a suitable live node.
It does not execute commands or accept arbitrary network destinations.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import threading
import time
from typing import Optional


@dataclass(frozen=True)
class NodeRecord:
    node_id: str
    architecture: str
    logical_cpus: int
    memory_mb: int
    cpu_score: float
    accelerators: tuple[str, ...]
    transport: str
    last_seen: float


class NodeRegistry:
    """Thread-safe in-memory registry with heartbeat expiry."""

    def __init__(self, heartbeat_ttl: float = 45.0, clock=time.monotonic):
        if heartbeat_ttl <= 0:
            raise ValueError("heartbeat_ttl must be positive")
        self.heartbeat_ttl = float(heartbeat_ttl)
        self._clock = clock
        self._nodes: dict[str, NodeRecord] = {}
        self._lock = threading.RLock()

    @staticmethod
    def _validate(node_id, architecture, logical_cpus, memory_mb, cpu_score,
                  accelerators, transport):
        if not isinstance(node_id, str) or not node_id or len(node_id) > 128:
            raise ValueError("invalid node_id")
        if not isinstance(architecture, str) or not architecture or len(architecture) > 32:
            raise ValueError("invalid architecture")
        if type(logical_cpus) is not int or not 1 <= logical_cpus <= 4096:
            raise ValueError("logical_cpus must be in 1..4096")
        if type(memory_mb) is not int or not 1 <= memory_mb <= 2**30:
            raise ValueError("memory_mb must be a positive integer")
        if isinstance(cpu_score, bool) or not isinstance(cpu_score, (int, float)) or not math.isfinite(cpu_score) or cpu_score <= 0:
            raise ValueError("cpu_score must be finite and positive")
        if not isinstance(accelerators, (list, tuple)) or any(not isinstance(x, str) or len(x) > 64 for x in accelerators):
            raise ValueError("accelerators must be strings")
        if not isinstance(transport, str) or not transport or len(transport) > 64:
            raise ValueError("invalid transport")

    def heartbeat(self, *, node_id: str, architecture: str, logical_cpus: int,
                  memory_mb: int, cpu_score: float = 1.0,
                  accelerators=(), transport: str = "https-relay") -> NodeRecord:
        self._validate(node_id, architecture, logical_cpus, memory_mb,
                       cpu_score, accelerators, transport)
        record = NodeRecord(node_id, architecture, logical_cpus, memory_mb,
                            float(cpu_score), tuple(accelerators), transport,
                            self._clock())
        with self._lock:
            self._nodes[node_id] = record
        return record

    def live_nodes(self):
        now = self._clock()
        with self._lock:
            expired = [key for key, value in self._nodes.items()
                       if now - value.last_seen > self.heartbeat_ttl]
            for key in expired:
                del self._nodes[key]
            return tuple(sorted(self._nodes.values(), key=lambda n: n.node_id))

    def get(self, node_id: str) -> Optional[NodeRecord]:
        return next((n for n in self.live_nodes() if n.node_id == node_id), None)

    def inventory(self):
        return [asdict(n) for n in self.live_nodes()]


class WorkloadScheduler:
    """Small deterministic capability-aware placement policy."""

    def __init__(self, registry: NodeRegistry):
        self.registry = registry

    def select(self, *, min_memory_mb: int = 1, min_logical_cpus: int = 1,
               architecture: Optional[str] = None,
               accelerator: Optional[str] = None) -> NodeRecord:
        if type(min_memory_mb) is not int or min_memory_mb < 1:
            raise ValueError("min_memory_mb must be a positive integer")
        if type(min_logical_cpus) is not int or min_logical_cpus < 1:
            raise ValueError("min_logical_cpus must be a positive integer")
        candidates = [
            n for n in self.registry.live_nodes()
            if n.memory_mb >= min_memory_mb
            and n.logical_cpus >= min_logical_cpus
            and (architecture is None or n.architecture == architecture)
            and (accelerator is None or accelerator in n.accelerators)
        ]
        if not candidates:
            raise LookupError("no live node satisfies workload requirements")
        # Prefer compute capacity while modestly rewarding memory headroom.
        return max(candidates, key=lambda n: (
            n.cpu_score * n.logical_cpus * math.log2(n.memory_mb + 1),
            n.memory_mb, n.node_id
        ))

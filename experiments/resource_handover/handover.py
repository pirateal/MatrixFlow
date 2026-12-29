"""Deterministic model of a rolling, state-preserving MatrixFlow worker handover.

This is a control-plane qualification model, not a remote machine provisioner.
It exercises preparation, state replication, checksum verification, fencing,
promotion, rollback, and stale-worker rejection without requiring a 15-minute wait.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from hashlib import sha256
from typing import Dict, Optional

SUPPORTED_ARCHES = {"x86_64", "aarch64"}

class HandoverError(RuntimeError):
    pass

@dataclass
class Worker:
    worker_id: str
    arch: str
    healthy: bool = True
    prepared: bool = False
    active: bool = False
    epoch: int = 0
    state: bytes = b""

    @property
    def digest(self) -> str:
        return sha256(self.state).hexdigest()

@dataclass
class HandoverCoordinator:
    """Single-writer coordinator with monotonically increasing fencing epochs."""
    workers: Dict[str, Worker] = field(default_factory=dict)
    active_id: Optional[str] = None
    epoch: int = 0
    committed_digest: str = ""

    def register(self, worker: Worker) -> None:
        if worker.arch not in SUPPORTED_ARCHES:
            raise HandoverError(f"unsupported architecture: {worker.arch}")
        if worker.worker_id in self.workers:
            raise HandoverError(f"duplicate worker: {worker.worker_id}")
        self.workers[worker.worker_id] = worker

    def bootstrap(self, worker_id: str, state: bytes) -> None:
        worker = self._worker(worker_id)
        if self.active_id is not None:
            raise HandoverError("already bootstrapped")
        if not worker.healthy:
            raise HandoverError("cannot bootstrap unhealthy worker")
        self.epoch = 1
        worker.state = bytes(state)
        worker.epoch = self.epoch
        worker.prepared = True
        worker.active = True
        self.active_id = worker_id
        self.committed_digest = worker.digest

    def prepare(self, candidate_id: str) -> str:
        """Copy committed state to a healthy candidate and verify it before cutover."""
        candidate = self._worker(candidate_id)
        if self.active_id is None:
            raise HandoverError("no active worker")
        if candidate_id == self.active_id:
            raise HandoverError("candidate is already active")
        if not candidate.healthy:
            raise HandoverError("candidate is unhealthy")
        source = self._worker(self.active_id)
        if source.digest != self.committed_digest:
            raise HandoverError("active state differs from committed state")
        candidate.state = bytes(source.state)
        candidate.prepared = True
        if candidate.digest != self.committed_digest:
            candidate.prepared = False
            raise HandoverError("replica checksum mismatch")
        return candidate.digest

    def commit_handover(self, candidate_id: str) -> int:
        """Fence the old worker, then promote the already-verified candidate."""
        candidate = self._worker(candidate_id)
        if not candidate.healthy or not candidate.prepared:
            raise HandoverError("candidate is not healthy and prepared")
        if candidate.digest != self.committed_digest:
            raise HandoverError("candidate replica is stale or corrupt")
        old = self._worker(self.active_id) if self.active_id else None
        self.epoch += 1
        candidate.epoch = self.epoch
        candidate.active = True
        self.active_id = candidate_id
        if old is not None:
            old.active = False
        return self.epoch

    def accept_write(self, worker_id: str, fencing_epoch: int, payload: bytes) -> None:
        worker = self._worker(worker_id)
        if worker_id != self.active_id or fencing_epoch != self.epoch:
            raise HandoverError("stale worker rejected by fencing token")
        if not worker.healthy:
            raise HandoverError("active worker is unhealthy")
        worker.state = bytes(payload)
        self.committed_digest = worker.digest

    def recover_to(self, candidate_id: str) -> int:
        if self.active_id is not None and self._worker(self.active_id).healthy:
            raise HandoverError("active worker is still healthy; use planned handover")
        return self.commit_handover(candidate_id)

    def _worker(self, worker_id: Optional[str]) -> Worker:
        if worker_id is None or worker_id not in self.workers:
            raise HandoverError(f"unknown worker: {worker_id}")
        return self.workers[worker_id]

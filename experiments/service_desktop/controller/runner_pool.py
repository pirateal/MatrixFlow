"""GitHub-runner resource pool admission, placement and safe rotation primitives.

This module models runner lifecycle and pool decisions. GitHub Actions jobs
perform the actual ephemeral runner acquisition; a durable shared registry is
still required before independent workflows can coordinate production leases.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from threading import RLock
from typing import Mapping


SUPPORTED_ARCHES = {"x86_64", "arm64"}
LIVE_STATES = {"READY", "BUSY", "DRAINING"}


class PoolError(RuntimeError):
    pass


@dataclass(frozen=True)
class WorkerProfile:
    worker_id: str
    architecture: str
    cpu_count: int
    memory_mb: int
    l3_bytes: int
    benchmark_score: float = 0.0
    network_rtt_ms: float = 0.0


@dataclass
class WorkerRecord:
    profile: WorkerProfile
    state: str
    last_heartbeat: float
    active_jobs: int = 0
    completed_jobs: int = 0


class RunnerPool:
    """Thread-safe in-process pool state; persistence is supplied separately."""

    def __init__(self, heartbeat_timeout: float = 90.0, min_ready: int = 1):
        if heartbeat_timeout <= 0 or min_ready < 1:
            raise ValueError("heartbeat_timeout and min_ready must be positive")
        self.heartbeat_timeout = float(heartbeat_timeout)
        self.min_ready = int(min_ready)
        self._workers: dict[str, WorkerRecord] = {}
        self._lock = RLock()

    @staticmethod
    def _validate_profile(profile: WorkerProfile) -> None:
        if not profile.worker_id or len(profile.worker_id) > 128:
            raise ValueError("worker_id must contain 1..128 characters")
        if profile.architecture not in SUPPORTED_ARCHES:
            raise ValueError("unsupported runner architecture")
        if profile.cpu_count < 1 or profile.memory_mb < 512 or profile.l3_bytes < 0:
            raise ValueError("invalid hardware profile")
        if profile.benchmark_score < 0 or profile.network_rtt_ms < 0:
            raise ValueError("benchmark score and RTT cannot be negative")

    def admit(self, profile: WorkerProfile, now: float) -> WorkerRecord:
        self._validate_profile(profile)
        with self._lock:
            if profile.worker_id in self._workers:
                raise PoolError("worker identity already exists")
            record = WorkerRecord(profile, "READY", now)
            self._workers[profile.worker_id] = record
            return record

    def heartbeat(self, worker_id: str, now: float, active_jobs: int | None = None) -> WorkerRecord:
        with self._lock:
            record = self._workers.get(worker_id)
            if record is None or record.state == "OFFLINE":
                raise PoolError("unknown or retired worker")
            if active_jobs is not None:
                if active_jobs < 0:
                    raise ValueError("active_jobs cannot be negative")
                record.active_jobs = active_jobs
            record.last_heartbeat = now
            if record.state == "READY" and record.active_jobs:
                record.state = "BUSY"
            elif record.state == "BUSY" and not record.active_jobs:
                record.state = "READY"
            return record

    def mark_stale(self, now: float) -> list[str]:
        with self._lock:
            stale = []
            for worker_id, record in self._workers.items():
                if record.state != "OFFLINE" and now - record.last_heartbeat > self.heartbeat_timeout:
                    record.state = "OFFLINE"
                    stale.append(worker_id)
            return stale

    def dispatch(self, now: float, architecture: str | None = None) -> WorkerRecord:
        with self._lock:
            self.mark_stale(now)
            candidates = [
                r for r in self._workers.values()
                if r.state == "READY" and r.active_jobs == 0
                and (architecture is None or r.profile.architecture == architecture)
            ]
            if not candidates:
                raise PoolError("no healthy idle worker matches the request")
            # Cache-first, then benchmark score, then lower RTT.
            selected = max(
                candidates,
                key=lambda r: (r.profile.l3_bytes, r.profile.benchmark_score,
                               -r.profile.network_rtt_ms, r.profile.worker_id),
            )
            selected.state = "BUSY"
            selected.active_jobs = 1
            return selected

    def complete_job(self, worker_id: str, now: float) -> WorkerRecord:
        with self._lock:
            record = self._workers.get(worker_id)
            if record is None or record.state not in {"BUSY", "DRAINING"} or record.active_jobs < 1:
                raise PoolError("worker has no active job to complete")
            record.active_jobs -= 1
            record.completed_jobs += 1
            record.last_heartbeat = now
            if record.state == "BUSY" and record.active_jobs == 0:
                record.state = "READY"
            return record

    def rotate(self, retiring_id: str, replacement_id: str, now: float) -> WorkerRecord:
        """Begin drain only after a healthy same-architecture replacement exists."""
        with self._lock:
            self.mark_stale(now)
            old = self._workers.get(retiring_id)
            new = self._workers.get(replacement_id)
            if old is None or new is None or old.state == "OFFLINE":
                raise PoolError("retiring and replacement workers must be registered")
            if new.state not in {"READY", "BUSY"} or now - new.last_heartbeat > self.heartbeat_timeout:
                raise PoolError("replacement worker is not healthy")
            if old.profile.architecture != new.profile.architecture:
                raise PoolError("replacement architecture must match retiring worker")
            if old.state == "DRAINING":
                return old
            if old.state not in {"READY", "BUSY"}:
                raise PoolError("retiring worker cannot enter drain from its current state")
            ready_after = sum(
                1 for worker_id, r in self._workers.items()
                if worker_id != retiring_id and r.state in LIVE_STATES
                and now - r.last_heartbeat <= self.heartbeat_timeout
            )
            if ready_after < self.min_ready:
                raise PoolError("rotation would violate minimum healthy pool capacity")
            old.state = "DRAINING"
            return old

    def retire(self, worker_id: str) -> WorkerRecord:
        with self._lock:
            record = self._workers.get(worker_id)
            if record is None or record.state != "DRAINING":
                raise PoolError("worker must be draining before retirement")
            if record.active_jobs:
                raise PoolError("cannot retire worker while jobs are active")
            record.state = "OFFLINE"
            return record

    def snapshot(self, now: float) -> dict:
        with self._lock:
            self.mark_stale(now)
            records = list(self._workers.values())
            return {
                "worker_count": len(records),
                "ready": sum(r.state == "READY" for r in records),
                "busy": sum(r.state == "BUSY" for r in records),
                "draining": sum(r.state == "DRAINING" for r in records),
                "offline": sum(r.state == "OFFLINE" for r in records),
                "workers": [
                    {**asdict(r.profile), "state": r.state,
                     "last_heartbeat": r.last_heartbeat,
                     "active_jobs": r.active_jobs,
                     "completed_jobs": r.completed_jobs}
                    for r in sorted(records, key=lambda x: x.profile.worker_id)
                ],
            }


def profile_from_mapping(data: Mapping) -> WorkerProfile:
    """Build a validated profile from a runner's JSON hardware inventory."""
    return WorkerProfile(
        worker_id=str(data["worker_id"]),
        architecture=str(data["architecture"]),
        cpu_count=int(data["cpu_count"]),
        memory_mb=int(data["memory_mb"]),
        l3_bytes=int(data.get("l3_bytes", 0)),
        benchmark_score=float(data.get("benchmark_score", 0.0)),
        network_rtt_ms=float(data.get("network_rtt_ms", 0.0)),
    )

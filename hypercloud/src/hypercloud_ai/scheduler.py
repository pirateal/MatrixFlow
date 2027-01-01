"""Deterministic capability-aware scheduling for CPU research workers."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Worker:
    worker_id: str
    architecture: str
    logical_cpus: int
    memory_free_bytes: int
    storage_free_bytes: int
    healthy: bool = True
    accelerator_execution: bool = False


@dataclass(frozen=True)
class JobRequirements:
    min_cpus: int = 1
    min_memory_bytes: int = 0
    min_storage_bytes: int = 0
    architectures: tuple[str, ...] = ("x86_64", "amd64", "aarch64", "arm64")


def eligible_workers(
    workers: list[Worker], requirements: JobRequirements
) -> list[Worker]:
    """Return healthy CPU-only workers satisfying hard resource constraints."""
    if requirements.min_cpus < 1:
        raise ValueError("min_cpus must be at least one")
    result = [
        worker for worker in workers
        if worker.healthy
        and not worker.accelerator_execution
        and worker.logical_cpus >= requirements.min_cpus
        and worker.memory_free_bytes >= requirements.min_memory_bytes
        and worker.storage_free_bytes >= requirements.min_storage_bytes
        and worker.architecture.lower() in requirements.architectures
    ]
    return sorted(
        result,
        key=lambda w: (
            w.logical_cpus,
            w.memory_free_bytes,
            w.storage_free_bytes,
            w.worker_id,
        ),
        reverse=True,
    )

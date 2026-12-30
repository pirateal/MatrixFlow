"""Cohort-level overlap and checkpoint handover state machine.

This is an executable orchestration model. It does not itself keep GitHub
hosted VMs alive or launch successor workflow runs.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from threading import RLock


class RotationError(RuntimeError):
    pass


@dataclass
class Cohort:
    cohort_id: str
    architecture_slots: dict[str, int]
    healthy_workers: int
    state: str = "ACQUIRING"


@dataclass
class Task:
    task_id: str
    architecture: str
    worker_id: str
    generation: int = 1
    state: str = "RUNNING"
    checkpoint_sequence: int = 0
    checkpoint_digest: str | None = None
    result_digest: str | None = None


class CohortRotation:
    """Promote a healthy successor, checkpoint/reassign tasks, then retire old."""

    def __init__(self, active: Cohort):
        if active.state not in {"ACTIVE", "DRAINING"}:
            raise ValueError("initial cohort must be ACTIVE")
        self.active = active
        self.successor: Cohort | None = None
        self.tasks: dict[str, Task] = {}
        self._lock = RLock()

    def register_task(self, task: Task) -> None:
        with self._lock:
            if task.task_id in self.tasks:
                raise RotationError("task already registered")
            if task.architecture not in self.active.architecture_slots:
                raise RotationError("task architecture is not supported by active cohort")
            self.tasks[task.task_id] = task

    def acquire_successor(self, cohort: Cohort) -> None:
        with self._lock:
            if self.successor is not None and self.successor.state not in {"RETIRED", "FAILED"}:
                raise RotationError("a successor cohort is already in progress")
            if cohort.cohort_id == self.active.cohort_id:
                raise RotationError("successor must have a distinct cohort identity")
            if cohort.state != "ACQUIRING":
                raise RotationError("successor must start in ACQUIRING state")
            self.successor = cohort

    def qualify_successor(self, healthy_workers: int, architecture_slots: dict[str, int]) -> None:
        with self._lock:
            if self.successor is None or self.successor.state != "ACQUIRING":
                raise RotationError("no successor is being acquired")
            if healthy_workers < 1 or any(v < 0 for v in architecture_slots.values()):
                raise RotationError("successor must have healthy capacity")
            required = {a for a, count in self.active.architecture_slots.items() if count > 0}
            if not required.issubset({a for a, count in architecture_slots.items() if count > 0}):
                raise RotationError("successor must preserve active architecture coverage")
            if sum(architecture_slots.values()) > healthy_workers:
                raise RotationError("architecture slots exceed healthy worker count")
            self.successor.architecture_slots = dict(architecture_slots)
            self.successor.healthy_workers = healthy_workers
            self.successor.state = "READY"

    def promote_successor(self) -> None:
        with self._lock:
            if self.successor is None or self.successor.state != "READY":
                raise RotationError("successor is not qualified and ready")
            if self.active.state != "ACTIVE":
                raise RotationError("active cohort is not in ACTIVE state")
            self.successor.state = "ACTIVE"
            self.active.state = "DRAINING"

    def checkpoint_task(self, task_id: str, worker_id: str, sequence: int, digest: str) -> Task:
        with self._lock:
            task = self.tasks.get(task_id)
            if task is None or task.state != "RUNNING" or task.worker_id != worker_id:
                raise RotationError("task is not running on the supplied worker")
            if sequence <= task.checkpoint_sequence or not digest:
                raise RotationError("checkpoint sequence must advance and digest must be present")
            task.checkpoint_sequence = sequence
            task.checkpoint_digest = digest
            task.state = "CHECKPOINTED"
            return task

    def handoff_task(self, task_id: str, replacement_worker_id: str, replacement_architecture: str) -> Task:
        with self._lock:
            task = self.tasks.get(task_id)
            if self.successor is None or self.successor.state != "ACTIVE":
                raise RotationError("successor must be active before task handover")
            if task is None or task.state != "CHECKPOINTED" or not task.checkpoint_digest:
                raise RotationError("task must have a verified checkpoint before handover")
            if task.architecture not in self.successor.architecture_slots:
                raise RotationError("successor has no matching architecture")
            if not replacement_worker_id:
                raise RotationError("replacement worker identity is required")
            if replacement_architecture != task.architecture:
                raise RotationError("replacement worker architecture must match task architecture")
            task.worker_id = replacement_worker_id
            task.generation += 1
            task.state = "RUNNING"
            return task

    def complete_task(self, task_id: str, worker_id: str, generation: int, result_digest: str) -> Task:
        with self._lock:
            task = self.tasks.get(task_id)
            if task is None or task.state != "RUNNING":
                raise RotationError("task is not running")
            if task.worker_id != worker_id or task.generation != generation:
                raise RotationError("stale worker or fencing generation")
            if not result_digest:
                raise RotationError("result digest is required")
            task.result_digest = result_digest
            task.state = "COMPLETED"
            return task

    def retire_active(self) -> None:
        with self._lock:
            if self.active.state != "DRAINING":
                raise RotationError("active cohort must be draining")
            unfinished = [t.task_id for t in self.tasks.values()
                          if t.state != "COMPLETED" and t.worker_id.startswith(self.active.cohort_id + ":")]
            if unfinished:
                raise RotationError(f"active cohort still owns unfinished tasks: {unfinished}")
            self.active.state = "RETIRED"

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "active": {"cohort_id": self.active.cohort_id, "state": self.active.state},
                "successor": None if self.successor is None else {
                    "cohort_id": self.successor.cohort_id,
                    "state": self.successor.state,
                    "healthy_workers": self.successor.healthy_workers,
                    "architecture_slots": dict(self.successor.architecture_slots),
                },
                "tasks": {
                    key: {"worker_id": task.worker_id, "architecture": task.architecture,
                          "generation": task.generation, "state": task.state,
                          "checkpoint_sequence": task.checkpoint_sequence,
                          "result_digest": task.result_digest}
                    for key, task in sorted(self.tasks.items())
                },
            }

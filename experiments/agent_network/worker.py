"""Minimal worker lifecycle with an injected executor.

No shell, Python, network, or filesystem executor is enabled by this module.
That separation keeps model output away from host execution until a hardened
sandbox backend is implemented and reviewed.
"""
from __future__ import annotations

import time
from typing import Any, Dict, Protocol

from policy import PermissionPolicy
from protocol import TaskRequest, TaskResult


class Executor(Protocol):
    def execute(self, task: TaskRequest) -> Dict[str, Any]:
        """Execute one already-authorized task and return a JSON object."""


class Worker:
    def __init__(self, worker_id: str, executor: Executor, policy: PermissionPolicy = None):
        if not worker_id or len(worker_id) > 128:
            raise ValueError("worker_id must be a non-empty identifier")
        self.worker_id = worker_id
        self.executor = executor
        self.policy = policy or PermissionPolicy()

    def process(self, task: TaskRequest) -> TaskResult:
        started = time.time()
        try:
            task.validate()
            self.policy.authorize(task, task.capability)
            output = self.executor.execute(task)
            if not isinstance(output, dict):
                raise TypeError("executor must return a dictionary")
            result = TaskResult(
                task_id=task.task_id,
                worker_id=self.worker_id,
                status="success",
                output=output,
                started_at=started,
                finished_at=time.time(),
            )
        except Exception as exc:
            result = TaskResult(
                task_id=getattr(task, "task_id", "invalid-task"),
                worker_id=self.worker_id,
                status="failed",
                error="%s: %s" % (type(exc).__name__, str(exc))[:2048],
                started_at=started,
                finished_at=time.time(),
            )
        result.validate()
        return result


class FakeExecutor:
    """Deterministic executor for unit tests; never invokes host commands."""

    def __init__(self, responses: Dict[str, Dict[str, Any]] = None):
        self.responses = responses or {}
        self.calls = []

    def execute(self, task: TaskRequest) -> Dict[str, Any]:
        self.calls.append(task.task_id)
        return dict(self.responses.get(task.capability, {"accepted": True}))

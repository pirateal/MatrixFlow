"""Routes explicitly registered capabilities to bounded executors."""
from __future__ import annotations

from protocol import TaskRequest


class MatrixFlowToolExecutor:
    def __init__(self, system_executor, public_executor=None):
        self.system_executor = system_executor
        self.public_executor = public_executor

    def execute(self, task: TaskRequest) -> dict:
        if task.capability == "system.inspect":
            return self.system_executor.execute(task)
        if task.capability.startswith("public.") and self.public_executor is not None:
            return self.public_executor.execute(task)
        raise PermissionError("no executor is enabled for this capability")

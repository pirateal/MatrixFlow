"""Dispatch validated model proposals to the worker under explicit grants."""
from __future__ import annotations

import uuid
from typing import Iterable

from protocol import TaskRequest, TaskResult
from tool_calls import ToolCall, ToolRegistry
from worker import Worker


class ToolDispatcher:
    """Maps model tool names to capabilities; never accepts arbitrary commands."""

    def __init__(
        self,
        worker: Worker,
        registry: ToolRegistry,
        granted_capabilities: Iterable[str] = ("system.inspect",),
    ):
        self.worker = worker
        self.registry = registry
        self.granted_capabilities = frozenset(granted_capabilities)

    def dispatch(self, call: ToolCall) -> TaskResult:
        self.registry.validate(call.name, call.arguments)
        if call.name != "system.inspect":
            raise PermissionError("tool has no worker dispatcher")
        if call.name not in self.granted_capabilities:
            raise PermissionError("tool capability is not granted by dispatcher")
        task = TaskRequest(
            task_id="model-" + uuid.uuid4().hex,
            capability=call.name,
            payload=dict(call.arguments),
            permissions=(call.name,),
        )
        return self.worker.process(task)

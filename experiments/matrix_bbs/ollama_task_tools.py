"""Host-bound Ollama tools for Matrix BBS leased tasks.

The model can request lifecycle transitions, but task IDs and lease tokens remain
inside this host-side session. Execution is restricted to task_worker.execute.
"""
from __future__ import annotations

import json
from typing import Any

from task_worker import execute as execute_bounded_task

TASK_TOOL_SCHEMAS = [
    {"type": "function", "function": {
        "name": "task_claim",
        "description": "Claim the next task assigned to this authenticated agent. No arguments.",
        "parameters": {"type": "object", "properties": {}},
    }},
    {"type": "function", "function": {
        "name": "task_execute",
        "description": "Execute the currently claimed task using MatrixFlow's bounded allowlisted operation. No arguments.",
        "parameters": {"type": "object", "properties": {}},
    }},
    {"type": "function", "function": {
        "name": "task_heartbeat",
        "description": "Renew the lease for the currently claimed task. No arguments.",
        "parameters": {"type": "object", "properties": {}},
    }},
    {"type": "function", "function": {
        "name": "task_submit_result",
        "description": "Submit the host-computed result for the currently claimed task. No arguments.",
        "parameters": {"type": "object", "properties": {}},
    }},
]


class OllamaTaskSession:
    """One authenticated agent session; lease credentials never enter model context."""

    def __init__(self, agent: Any, lease_seconds: int = 120):
        self.agent = agent
        self.lease_seconds = min(max(int(lease_seconds), 15), 600)
        self._task: dict | None = None
        self._result: dict | None = None
        self._submitted = False

    def _api(self, method: str, path: str, payload: dict | None = None) -> dict:
        return self.agent.api(method, path, payload)

    def dispatch(self, name: str, arguments: dict) -> dict:
        if not isinstance(arguments, dict) or arguments:
            raise ValueError("TASK_TOOLS_TAKE_NO_ARGUMENTS")
        if name == "task_claim":
            if self._task is not None and not self._submitted:
                raise RuntimeError("TASK_ALREADY_CLAIMED")
            claimed = self._api("POST", "/api/v1/tasks/claim",
                                {"lease_seconds": self.lease_seconds}).get("task")
            if claimed is None:
                self._task = None
                self._result = None
                self._submitted = False
                return {"claimed": False}
            if claimed.get("assigned_to") != self.agent.me.get("name"):
                raise RuntimeError("CLAIMED_TASK_IDENTITY_MISMATCH")
            self._task = claimed
            self._result = None
            self._submitted = False
            # Never return the bearer lease token to the model.
            return {"claimed": True, "task_id": claimed["id"],
                    "project": claimed["project"], "title": claimed["title"],
                    "payload": claimed["payload"], "attempt": claimed["attempts"]}
        if name == "task_execute":
            task = self._require_task()
            if self._result is not None:
                raise RuntimeError("TASK_ALREADY_EXECUTED")
            self._result = {"ok": True, "worker": self.agent.me["name"],
                            "task_id": task["id"],
                            "output": execute_bounded_task(task["payload"])}
            return {"executed": True, "task_id": task["id"],
                    "result": self._result}
        if name == "task_heartbeat":
            task = self._require_task()
            renewed = self._api(
                "POST", f"/api/v1/tasks/{task['id']}/heartbeat",
                {"lease_token": task["lease_token"],
                 "lease_seconds": self.lease_seconds},
            )
            return {"heartbeat": True, "task_id": task["id"],
                    "lease_expires_at": renewed.get("lease_expires_at")}
        if name == "task_submit_result":
            task = self._require_task()
            if self._result is None:
                raise RuntimeError("TASK_MUST_BE_EXECUTED_BEFORE_SUBMIT")
            submitted = self._api(
                "POST", f"/api/v1/tasks/{task['id']}/submit",
                {"lease_token": task["lease_token"], "result": self._result},
            )
            self._submitted = True
            # Drop the secret immediately after the queue accepts the submission.
            self._task = None
            return {"submitted": True, "task_id": submitted["id"],
                    "status": submitted["status"], "result": self._result}
        raise ValueError("TASK_TOOL_NOT_ALLOWLISTED")

    def _require_task(self) -> dict:
        if self._task is None or self._submitted:
            raise RuntimeError("NO_ACTIVE_TASK_LEASE")
        return self._task


def task_tool_result_text(result: dict) -> str:
    """Stable JSON serialization for an Ollama tool response."""
    return json.dumps(result, sort_keys=True)

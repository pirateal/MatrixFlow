"""Versioned, dependency-free protocol types for MatrixFlow agent jobs.

This module validates data only. It does not execute model output or tools.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import re
from typing import Any, Dict, Mapping, Tuple

PROTOCOL_VERSION = 1
MAX_INPUT_BYTES = 64 * 1024
_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$")
_ALLOWED_CAPABILITIES = {
    "system.inspect", "public.weather", "public.vulnerability", "public.web_read",\n    "public.research_search", "public.knowledge_lookup", "public.ai_fallback",\n    "public.github_repo", "project.read", "project.write", "python.run",
    "shell.run", "http.request", "github.read", "github.write",
    "benchmark.run",
}
_ALLOWED_STATUSES = {"success", "failed", "timed_out", "cancelled", "needs_approval"}


class ProtocolError(ValueError):
    """Raised when an incoming protocol message is invalid."""


@dataclass(frozen=True)
class ResourceBudget:
    cpu_seconds: int = 10
    memory_mb: int = 256
    wall_time_seconds: int = 30
    max_processes: int = 4
    max_output_bytes: int = 32768

    def validate(self) -> None:
        for name, value in asdict(self).items():
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ProtocolError("%s must be a positive integer" % name)
        if self.wall_time_seconds > 3600 or self.memory_mb > 65536:
            raise ProtocolError("resource budget exceeds protocol safety ceiling")


@dataclass(frozen=True)
class TaskRequest:
    task_id: str
    capability: str
    payload: Dict[str, Any]
    permissions: Tuple[str, ...] = field(default_factory=tuple)
    allowed_paths: Tuple[str, ...] = field(default_factory=tuple)
    allowed_hosts: Tuple[str, ...] = field(default_factory=tuple)
    timeout_seconds: int = 30
    resource_budget: ResourceBudget = field(default_factory=ResourceBudget)
    protocol_version: int = PROTOCOL_VERSION
    parent_task_id: str = ""
    idempotency_key: str = ""

    def validate(self) -> None:
        if self.protocol_version != PROTOCOL_VERSION:
            raise ProtocolError("unsupported protocol_version")
        if not _ID_RE.fullmatch(self.task_id):
            raise ProtocolError("invalid task_id")
        if self.parent_task_id and not _ID_RE.fullmatch(self.parent_task_id):
            raise ProtocolError("invalid parent_task_id")
        if self.idempotency_key and not _ID_RE.fullmatch(self.idempotency_key):
            raise ProtocolError("invalid idempotency_key")
        if self.capability not in _ALLOWED_CAPABILITIES:
            raise ProtocolError("unknown capability")
        if not isinstance(self.payload, dict):
            raise ProtocolError("payload must be an object")
        if len(json.dumps(self.payload, separators=(",", ":"), ensure_ascii=True).encode("utf-8")) > MAX_INPUT_BYTES:
            raise ProtocolError("payload exceeds size limit")
        if isinstance(self.timeout_seconds, bool) or not isinstance(self.timeout_seconds, int):
            raise ProtocolError("timeout_seconds must be an integer")
        if not 1 <= self.timeout_seconds <= 3600:
            raise ProtocolError("timeout_seconds outside allowed range")
        if len(set(self.permissions)) != len(self.permissions):
            raise ProtocolError("permissions must not contain duplicates")
        if any(p not in _ALLOWED_CAPABILITIES for p in self.permissions):
            raise ProtocolError("permissions contains an unknown capability")
        if any(not isinstance(p, str) or not p for p in self.allowed_paths):
            raise ProtocolError("allowed_paths must contain non-empty strings")
        if any(not isinstance(h, str) or not h or "/" in h for h in self.allowed_hosts):
            raise ProtocolError("allowed_hosts must contain hostnames only")
        self.resource_budget.validate()

    def to_dict(self) -> Dict[str, Any]:
        self.validate()
        result = asdict(self)
        result["permissions"] = list(self.permissions)
        result["allowed_paths"] = list(self.allowed_paths)
        result["allowed_hosts"] = list(self.allowed_hosts)
        return result

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "TaskRequest":
        if not isinstance(raw, Mapping):
            raise ProtocolError("task must be an object")
        allowed = {
            "task_id", "capability", "payload", "permissions", "allowed_paths",
            "allowed_hosts", "timeout_seconds", "resource_budget",
            "protocol_version", "parent_task_id", "idempotency_key",
        }
        unknown = set(raw) - allowed
        if unknown:
            raise ProtocolError("unknown task fields: %s" % ", ".join(sorted(unknown)))
        try:
            budget = ResourceBudget(**dict(raw.get("resource_budget", {})))
            task = cls(
                task_id=raw["task_id"],
                capability=raw["capability"],
                payload=dict(raw.get("payload", {})),
                permissions=tuple(raw.get("permissions", ())),
                allowed_paths=tuple(raw.get("allowed_paths", ())),
                allowed_hosts=tuple(raw.get("allowed_hosts", ())),
                timeout_seconds=raw.get("timeout_seconds", 30),
                resource_budget=budget,
                protocol_version=raw.get("protocol_version", PROTOCOL_VERSION),
                parent_task_id=raw.get("parent_task_id", ""),
                idempotency_key=raw.get("idempotency_key", ""),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ProtocolError("malformed task: %s" % exc) from exc
        task.validate()
        return task


@dataclass(frozen=True)
class TaskResult:
    task_id: str
    worker_id: str
    status: str
    output: Dict[str, Any] = field(default_factory=dict)
    error: str = ""
    started_at: float = 0.0
    finished_at: float = 0.0
    protocol_version: int = PROTOCOL_VERSION

    def validate(self) -> None:
        if self.protocol_version != PROTOCOL_VERSION:
            raise ProtocolError("unsupported result protocol_version")
        if not _ID_RE.fullmatch(self.task_id) or not _ID_RE.fullmatch(self.worker_id):
            raise ProtocolError("invalid task or worker identity")
        if self.status not in _ALLOWED_STATUSES:
            raise ProtocolError("invalid task status")
        if not isinstance(self.output, dict):
            raise ProtocolError("result output must be an object")
        if self.finished_at and self.started_at and self.finished_at < self.started_at:
            raise ProtocolError("finished_at precedes started_at")

    def to_dict(self) -> Dict[str, Any]:
        self.validate()
        return asdict(self)

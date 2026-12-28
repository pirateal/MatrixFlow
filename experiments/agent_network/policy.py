"""Default-deny capability checks for MatrixFlow agent tasks.

This is an authorization layer, not an operating-system sandbox. A real executor
must additionally enforce filesystem, process, network, and resource isolation.
"""
from __future__ import annotations

import os
from typing import Optional
from urllib.parse import urlsplit

from protocol import TaskRequest


class PolicyDenied(PermissionError):
    """Raised when a task requests a capability outside its grant."""


class ApprovalRequired(PolicyDenied):
    """Raised when an operation requires an explicit human approval."""


_MUTATING_CAPABILITIES = {"project.write", "shell.run", "github.write"}
_READ_ONLY_HTTP_METHODS = {"GET", "HEAD", "OPTIONS"}


def _within(path: str, root: str) -> bool:
    candidate = os.path.realpath(os.path.abspath(path))
    base = os.path.realpath(os.path.abspath(root))
    try:
        return os.path.commonpath([candidate, base]) == base
    except ValueError:
        return False


class PermissionPolicy:
    """Evaluate a requested tool operation against the task's explicit grants."""

    def authorize(
        self,
        task: TaskRequest,
        capability: str,
        *,
        path: Optional[str] = None,
        url: Optional[str] = None,
        method: str = "GET",
        approval_granted: bool = False,
    ) -> None:
        task.validate()
        if capability not in task.permissions:
            raise PolicyDenied("capability is not granted to this task")
        if capability in _MUTATING_CAPABILITIES and not approval_granted:
            raise ApprovalRequired("capability requires explicit approval")
        if path is not None:
            if not task.allowed_paths or not any(_within(path, root) for root in task.allowed_paths):
                raise PolicyDenied("path is outside the task's allowed roots")
        if url is not None:
            parsed = urlsplit(url)
            if parsed.scheme != "https" or not parsed.hostname:
                raise PolicyDenied("only HTTPS URLs are permitted")
            hosts = {host.lower().rstrip(".") for host in task.allowed_hosts}
            if parsed.hostname.lower().rstrip(".") not in hosts:
                raise PolicyDenied("URL host is not allowlisted")
            if method.upper() not in _READ_ONLY_HTTP_METHODS and not approval_granted:
                raise ApprovalRequired("non-read-only HTTP method requires approval")

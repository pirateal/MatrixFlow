"""Bounded, read-only host inspection executor.

Only returns basic CPU/runtime metadata. It does not read user files, enumerate
processes, invoke subprocesses, access the network, or accept command strings.
"""
from __future__ import annotations

import os
import platform
import sys
from typing import Any, Dict

from protocol import TaskRequest


class SystemInspectExecutor:
    ALLOWED_SCOPES = {"cpu", "runtime"}

    def execute(self, task: TaskRequest) -> Dict[str, Any]:
        if task.capability != "system.inspect":
            raise ValueError("executor only supports system.inspect")
        scope = task.payload.get("scope", "cpu")
        if scope not in self.ALLOWED_SCOPES:
            raise ValueError("unsupported inspection scope")
        output: Dict[str, Any] = {
            "scope": scope,
            "logical_cpu_count": os.cpu_count(),
            "platform": platform.system(),
            "machine": platform.machine(),
        }
        if scope == "runtime":
            output.update({
                "platform_release": platform.release(),
                "python_version": platform.python_version(),
                "python_implementation": platform.python_implementation(),
            })
        # POSIX sysconf is a read-only estimate; omit when unavailable.
        if hasattr(os, "sysconf"):
            try:
                pages = os.sysconf("SC_PHYS_PAGES")
                page_size = os.sysconf("SC_PAGE_SIZE")
                if isinstance(pages, int) and isinstance(page_size, int) and pages > 0 and page_size > 0:
                    output["physical_memory_bytes"] = pages * page_size
            except (OSError, ValueError, TypeError):
                pass
        return output

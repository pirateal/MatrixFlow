"""Portable, dependency-free host resource inventory."""

from __future__ import annotations

import os
import platform
import shutil
from pathlib import Path
from typing import Any


def _memory_bytes() -> int | None:
    # Linux: read MemTotal from procfs without requiring psutil.
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return None


def inventory(storage_path: str = ".") -> dict[str, Any]:
    """Return a best-effort inventory; never attempts to use a GPU."""
    disk = shutil.disk_usage(storage_path)
    return {
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "logical_cpu_count": os.cpu_count() or 1,
        "memory_total_bytes": _memory_bytes(),
        "storage_path": str(Path(storage_path).resolve()),
        "storage_total_bytes": disk.total,
        "storage_free_bytes": disk.free,
        "execution_policy": "cpu_only",
        "accelerator_use": "disabled",
    }


if __name__ == "__main__":
    import json
    print(json.dumps(inventory(), indent=2))

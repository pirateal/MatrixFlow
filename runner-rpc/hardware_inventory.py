#!/usr/bin/env python3
"""Record the actual CPU, memory and storage visible to a MatrixFlow runner."""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import platform
import shutil
import subprocess
from datetime import datetime, timezone


def read_text(path: str) -> str | None:
    try:
        return pathlib.Path(path).read_text().strip()
    except OSError:
        return None


def cpu_quota() -> int | None:
    raw = read_text("/sys/fs/cgroup/cpu.max")
    if not raw:
        return None
    quota, period = raw.split()[:2]
    if quota == "max":
        return None
    return max(1, (int(quota) + int(period) - 1) // int(period))


def memory_limit_bytes() -> int | None:
    raw = read_text("/sys/fs/cgroup/memory.max")
    if not raw or raw == "max":
        return None
    try:
        return int(raw)
    except ValueError:
        return None


def memory_total_bytes() -> int | None:
    raw = read_text("/proc/meminfo")
    if not raw:
        return None
    for line in raw.splitlines():
        if line.startswith("MemTotal:"):
            return int(line.split()[1]) * 1024
    return None

def memory_available_bytes() -> int | None:
    raw = read_text("/proc/meminfo")
    if not raw:
        return None
    for line in raw.splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) * 1024
    return None


def cpu_model() -> str | None:
    raw = read_text("/proc/cpuinfo")
    if not raw:
        return None
    for line in raw.splitlines():
        if line.lower().startswith("model name"):
            return line.split(":", 1)[1].strip()
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--node", type=int, required=True)
    parser.add_argument("--requested-threads", type=int, default=4)
    parser.add_argument("--output", default="hardware-inventory.json")
    args = parser.parse_args()

    disk = shutil.disk_usage("/")
    visible_cpus = os.cpu_count() or 1
    quota_cpus = cpu_quota()
    usable_cpus = min(visible_cpus, quota_cpus) if quota_cpus else visible_cpus
    memory_limit = memory_limit_bytes()
    memory_total = memory_total_bytes()
    data = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "runner_node": args.node,
        "os": platform.platform(),
        "architecture": platform.machine(),
        "cpu_model": cpu_model(),
        "os_visible_cpus": visible_cpus,
        "cgroup_cpu_quota": quota_cpus,
        "estimated_usable_vcpus": usable_cpus,
        "requested_worker_threads": args.requested_threads,
        "memory_total_bytes": memory_total,
        "memory_available_bytes": memory_available_bytes(),
        "cgroup_memory_limit_bytes": memory_limit,
        "root_disk_total_bytes": disk.total,
        "root_disk_free_bytes": disk.free,
        "nproc": subprocess.run(
            ["nproc"], check=False, capture_output=True, text=True
        ).stdout.strip(),
    }
    pathlib.Path(args.output).write_text(json.dumps(data, indent=2) + "\n")
    print(json.dumps(data, indent=2))
    if usable_cpus < args.requested_threads:
        print(
            f"WARNING: requested {args.requested_threads} threads but only "
            f"{usable_cpus} usable CPUs were detected."
        )


if __name__ == "__main__":
    main()

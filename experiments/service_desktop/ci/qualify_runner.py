#!/usr/bin/env python3
"""Collect and validate real GitHub-hosted runner profiles for a cohort."""
import json
import os
import platform
import re
from pathlib import Path


def bytes_from_size(value):
    match = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*([KMG])?\s*B?\s*", value, re.I)
    if not match:
        return 0
    amount = float(match.group(1))
    unit = (match.group(2) or "").upper()
    return int(amount * {"": 1, "K": 1024, "M": 1024**2, "G": 1024**3}[unit])


def collect():
    machine = platform.machine().lower()
    arch = "arm64" if machine in ("aarch64", "arm64") else "x86_64" if machine in ("x86_64", "amd64") else machine
    mem = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        key, value = line.split(":", 1)
        mem[key] = int(value.strip().split()[0])
    l3 = 0
    root = Path("/sys/devices/system/cpu/cpu0/cache")
    for index in root.glob("index*"):
        try:
            if (index / "level").read_text().strip() == "3":
                l3 = max(l3, bytes_from_size((index / "size").read_text()))
        except OSError:
            pass
    run_id = os.environ.get("GITHUB_RUN_ID", "local")
    attempt = os.environ.get("GITHUB_RUN_ATTEMPT", "1")
    slot = os.environ["MATRIXFLOW_SLOT"]
    return {
        "worker_id": f"{run_id}-{attempt}-{slot}",
        "slot": slot,
        "architecture": arch,
        "cpu_count": os.cpu_count() or 1,
        "memory_mb": mem.get("MemTotal", 0) // 1024,
        "l3_bytes": l3,
        "runner_os": os.environ.get("RUNNER_OS", "unknown"),
        "runner_arch": os.environ.get("RUNNER_ARCH", "unknown"),
        "github_run_id": run_id,
        "github_run_attempt": attempt,
    }


if __name__ == "__main__":
    profile = collect()
    expected = os.environ["EXPECTED_ARCH"]
    if profile["architecture"] != expected:
        raise SystemExit(f"architecture mismatch: expected {expected}, got {profile['architecture']}")
    if profile["cpu_count"] < 2 or profile["memory_mb"] < 2048:
        raise SystemExit("runner below minimum CI qualification")
    Path("runner-profile-" + profile["slot"] + ".json").write_text(json.dumps(profile, indent=2) + "\n")
    print(json.dumps(profile, sort_keys=True))

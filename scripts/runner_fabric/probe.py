#!/usr/bin/env python3
"""Emit periodic health reports for a MatrixFlow GitHub-hosted runner node."""

from __future__ import annotations

import argparse
import json
import os
import platform
import socket
import time
from datetime import datetime, timezone
from pathlib import Path


def memory_kib() -> tuple[int | None, int | None]:
    try:
        values = {}
        for line in Path("/proc/meminfo").read_text().splitlines():
            key, value = line.split(":", 1)
            if key in {"MemTotal", "MemAvailable"}:
                values[key] = int(value.strip().split()[0])
        return values.get("MemTotal"), values.get("MemAvailable")
    except (OSError, ValueError):
        return None, None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--node", required=True)
    parser.add_argument("--minutes", type=int, default=2)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    if not 1 <= args.minutes <= 20:
        parser.error("--minutes must be between 1 and 20")

    total, available = memory_kib()
    started = time.monotonic()
    deadline = started + args.minutes * 60
    samples = []

    while True:
        now = datetime.now(timezone.utc)
        total, available = memory_kib()
        samples.append({
            "timestamp": now.isoformat(),
            "uptime_seconds": round(time.monotonic() - started, 1),
            "memory_total_kib": total,
            "memory_available_kib": available,
        })
        if time.monotonic() >= deadline:
            break
        time.sleep(10)

    report = {
        "node": str(args.node),
        "runner_name": os.environ.get("RUNNER_NAME", socket.gethostname()),
        "runner_os": os.environ.get("RUNNER_OS", platform.system()),
        "architecture": platform.machine(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "hostname": socket.gethostname(),
        "started_at": datetime.fromtimestamp(
            time.time() - (time.monotonic() - started), timezone.utc
        ).isoformat(),
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "heartbeat_samples": len(samples),
        "heartbeats": samples,
    }

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "heartbeats"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

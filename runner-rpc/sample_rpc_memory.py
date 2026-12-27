#!/usr/bin/env python3
"""Sample an RPC worker's RSS and host memory headroom during distributed inference."""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import pathlib
import time


def read_status(pid: int) -> tuple[int | None, int | None]:
    try:
        lines = pathlib.Path(f"/proc/{pid}/status").read_text().splitlines()
    except OSError:
        return None, None
    values = {}
    for line in lines:
        if line.startswith(("VmRSS:", "VmHWM:")):
            key, value, *_ = line.split()
            values[key.rstrip(":")] = int(value) * 1024
    return values.get("VmRSS"), values.get("VmHWM")


def read_mem_available() -> int | None:
    try:
        for line in pathlib.Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    except OSError:
        pass
    return None


def read_cgroup_current() -> int | None:
    try:
        return int(pathlib.Path("/sys/fs/cgroup/memory.current").read_text().strip())
    except (OSError, ValueError):
        return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pid", type=int, required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--interval", type=float, default=2.0)
    args = parser.parse_args()

    output = pathlib.Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow([
            "timestamp_utc", "server_rss_bytes", "server_hwm_bytes",
            "mem_available_bytes", "cgroup_memory_current_bytes",
        ])
        stream.flush()
        while True:
            rss, hwm = read_status(args.pid)
            if rss is None and not pathlib.Path(f"/proc/{args.pid}").exists():
                break
            writer.writerow([
                dt.datetime.now(dt.timezone.utc).isoformat(),
                rss, hwm, read_mem_available(), read_cgroup_current(),
            ])
            stream.flush()
            time.sleep(max(0.25, args.interval))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""CPU-only resident-memory qualification probe for MatrixFlow HyperCloud."""
import argparse
import hashlib
import json
import mmap
import os
import platform
import resource
import time
from pathlib import Path

GIB = 1024 ** 3
PAGE = os.sysconf("SC_PAGE_SIZE")

def read_meminfo():
    values = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        key, rest = line.split(":", 1)
        fields = rest.strip().split()
        if fields and fields[0].isdigit():
            values[key] = int(fields[0]) * 1024
    return values

def read_cgroup():
    result = {"limit_bytes": None, "current_bytes": None}
    for base in (Path("/sys/fs/cgroup"),):
        try:
            raw = (base / "memory.max").read_text().strip()
            if raw != "max":
                result["limit_bytes"] = int(raw)
            result["current_bytes"] = int((base / "memory.current").read_text().strip())
            return result
        except (OSError, ValueError):
            pass
    return result

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", required=True)
    ap.add_argument("--target-gib", type=float, default=8.0)
    ap.add_argument("--hold-seconds", type=int, default=20)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    mem = read_meminfo()
    cg = read_cgroup()
    available = mem.get("MemAvailable", 0)
    safe_bytes = int(available * 0.70)
    if cg["limit_bytes"] is not None and cg["current_bytes"] is not None:
        safe_bytes = min(safe_bytes, max(0, cg["limit_bytes"] - cg["current_bytes"] - GIB))
    target = min(int(args.target_gib * GIB), safe_bytes)
    target = (target // PAGE) * PAGE

    report = {
        "worker": args.worker,
        "machine": platform.machine(),
        "platform": platform.platform(),
        "page_size": PAGE,
        "mem_total_bytes": mem.get("MemTotal"),
        "mem_available_before_bytes": available,
        "cgroup": cg,
        "requested_bytes": int(args.target_gib * GIB),
        "allocated_bytes": target,
        "status": "started",
    }
    if target < 512 * 1024 * 1024:
        report.update(status="insufficient_safe_headroom", error="Less than 512 MiB safe allocation")
        Path(args.output).write_text(json.dumps(report, indent=2))
        raise SystemExit(2)

    started = time.perf_counter()
    pages = target // PAGE
    digest = hashlib.sha256()
    with mmap.mmap(-1, target, access=mmap.ACCESS_WRITE) as buf:
        # Touch every page so the allocation becomes resident, not merely virtual.
        for i in range(pages):
            value = (i * 131 + 17) & 0xFF
            buf[i * PAGE] = value
        write_seconds = time.perf_counter() - started

        verify_started = time.perf_counter()
        for i in range(pages):
            expected = (i * 131 + 17) & 0xFF
            actual = buf[i * PAGE]
            if actual != expected:
                raise RuntimeError(f"page verification failed at page {i}")
            digest.update(bytes((actual,)))
        verify_seconds = time.perf_counter() - verify_started
        time.sleep(max(0, args.hold_seconds))
        # Linux reports ru_maxrss in KiB.
        peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        final_mem = read_meminfo()
        report.update({
            "status": "passed",
            "pages_touched": pages,
            "write_seconds": round(write_seconds, 3),
            "verify_seconds": round(verify_seconds, 3),
            "hold_seconds": args.hold_seconds,
            "peak_rss_bytes": peak_rss,
            "mem_available_after_bytes": final_mem.get("MemAvailable"),
            "page_digest_sha256": digest.hexdigest(),
            "elapsed_seconds": round(time.perf_counter() - started, 3),
        })

    Path(args.output).write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))

if __name__ == "__main__":
    main()

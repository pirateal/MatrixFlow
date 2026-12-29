#!/usr/bin/env python3
"""Portable, read-only hardware inventory for MatrixFlow warm compute workers.

Linux sysfs/procfs are preferred because they expose cache sharing and NUMA
topology. Missing fields remain null; this tool never guesses cache capacity.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import re
import subprocess
from pathlib import Path


def read_text(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeError):
        return None


def parse_size(value: str | None) -> int | None:
    if not value:
        return None
    match = re.fullmatch(r"\s*(\d+)\s*([KMG]?)\s*", value, re.I)
    if not match:
        return None
    scale = {"": 1, "K": 1024, "M": 1024**2, "G": 1024**3}[match.group(2).upper()]
    return int(match.group(1)) * scale


def cpu_info() -> dict:
    cpuinfo = read_text(Path("/proc/cpuinfo")) or ""
    first = {}
    for line in cpuinfo.splitlines():
        if ":" in line:
            key, value = line.split(":", 1)
            first.setdefault(key.strip(), value.strip())
        if first.get("model name") and first.get("flags"):
            break
    flags = first.get("flags") or first.get("Features") or ""
    return {
        "vendor": first.get("vendor_id") or first.get("CPU implementer"),
        "model": first.get("model name") or first.get("Hardware") or platform.processor() or None,
        "flags": sorted(set(flags.split())),
    }


def cache_inventory(root: Path = Path("/sys/devices/system/cpu")) -> list[dict]:
    found = {}
    for index in root.glob("cpu[0-9]*/cache/index*"):
        level = read_text(index / "level")
        cache_type = read_text(index / "type")
        size_text = read_text(index / "size")
        shared = read_text(index / "shared_cpu_list")
        cache_id = read_text(index / "id")
        size = parse_size(size_text)
        if not level or not cache_type or size is None:
            continue
        key = (level, cache_type, shared or "", size, cache_id or "")
        found[key] = {
            "level": int(level),
            "type": cache_type,
            "size_bytes": size,
            "size_mib": round(size / (1024**2), 3),
            "shared_cpu_list": shared,
            "cache_id": cache_id,
        }
    return sorted(found.values(), key=lambda item: (item["level"], item["type"], item["shared_cpu_list"] or ""))


def topology() -> dict:
    cpu_root = Path("/sys/devices/system/cpu")
    cpu_ids = sorted(
        int(path.name[3:]) for path in cpu_root.glob("cpu[0-9]*")
        if path.name[3:].isdigit()
    )
    core_pairs = set()
    socket_ids = set()
    for cpu_id in cpu_ids:
        base = cpu_root / f"cpu{cpu_id}" / "topology"
        package = read_text(base / "physical_package_id")
        core = read_text(base / "core_id")
        if package is not None:
            socket_ids.add(package)
        if package is not None and core is not None:
            core_pairs.add((package, core))
    nodes = sorted(p.name for p in Path("/sys/devices/system/node").glob("node[0-9]*"))
    return {
        "logical_cpus": len(cpu_ids) or (os.cpu_count() or None),
        "physical_cores": len(core_pairs) or None,
        "sockets": len(socket_ids) or None,
        "numa_nodes": len(nodes) or None,
        "numa_node_names": nodes,
    }


def memory_bytes() -> int | None:
    text = read_text(Path("/proc/meminfo")) or ""
    match = re.search(r"^MemTotal:\s+(\d+)\s+kB", text, re.M)
    return int(match.group(1)) * 1024 if match else None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", help="write JSON profile to this path (also prints it)")
    args = parser.parse_args()

    caches = cache_inventory()
    profile = {
        "schema": "matrixflow.worker-hardware.v1",
        "architecture": platform.machine(),
        "platform": platform.platform(),
        "system": platform.system(),
        "release": platform.release(),
        "python": platform.python_version(),
        "cpu": cpu_info(),
        "topology": topology(),
        "memory_total_bytes": memory_bytes(),
        "caches": caches,
        "cache_summary": {
            f"L{level}_{kind.lower()}_domains": sum(
                1 for item in caches if item["level"] == level and item["type"] == kind
            )
            for level, kind in sorted({
                (item["level"], item["type"]) for item in caches
            })
        },
        "probe_notes": [
            "Cache entries are unique sharing domains, not per-core duplicates.",
            "Do not sum LLC domains and assume uniform access; correlate with NUMA topology.",
            "Missing sysfs/procfs fields are unavailable, not zero.",
        ],
    }
    rendered = json.dumps(profile, indent=2, sort_keys=True)
    if args.output:
        destination = Path(args.output)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

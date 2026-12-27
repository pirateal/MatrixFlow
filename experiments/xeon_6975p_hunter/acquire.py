#!/usr/bin/env python3
"""Acquire only Intel Xeon 6975P-C GitHub-hosted runners exposing 480 MiB L3."""
import argparse
import json
import os
import pathlib
import platform
import re
import subprocess
from datetime import datetime, timezone

MIB = 1024 * 1024
TARGET_L3_BYTES = 480 * MIB
TARGET_MODEL_RE = re.compile(r"\b6975p-c\b", re.IGNORECASE)

def utc():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")

def read(path):
    try:
        return path.read_text().strip()
    except OSError:
        return None

def size_bytes(raw):
    if not raw:
        return None
    suffix = raw[-1].upper()
    units = {"K": 1024, "M": MIB, "G": 1024 * MIB * 1024}
    try:
        return int(raw[:-1]) * units[suffix] if suffix in units else int(raw)
    except (ValueError, KeyError):
        return None

def inventory_l3():
    root = pathlib.Path("/sys/devices/system/cpu")
    groups = {}
    for cpu_cache in root.glob("cpu[0-9]*/cache/index*"):
        if read(cpu_cache / "level") != "3":
            continue
        raw_size = read(cpu_cache / "size")
        item = {
            "cpu_path": cpu_cache.parent.name,
            "index": cpu_cache.name,
            "level": "3",
            "type": read(cpu_cache / "type"),
            "id": read(cpu_cache / "id"),
            "size_raw": raw_size,
            "size_bytes": size_bytes(raw_size),
            "shared_cpu_list": read(cpu_cache / "shared_cpu_list"),
        }
        key = (
            item["level"], item["type"], item["id"],
            item["shared_cpu_list"], item["size_bytes"]
        )
        groups.setdefault(key, item)
    entries = list(groups.values())
    return entries, sum(x["size_bytes"] or 0 for x in entries)

def cpu_model():
    result = subprocess.run(
        ["lscpu"], capture_output=True, text=True, check=False
    )
    for line in result.stdout.splitlines():
        if line.lower().startswith("model name:"):
            return line.split(":", 1)[1].strip()
    for line in pathlib.Path("/proc/cpuinfo").read_text(errors="replace").splitlines():
        if line.lower().startswith("model name"):
            return line.split(":", 1)[1].strip()
    return "unknown"

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", choices=("A", "B"), required=True)
    parser.add_argument("--worker-id", required=True)
    parser.add_argument("--hold-seconds", type=int, default=2700)
    parser.add_argument("--output", default="candidate.json")
    args = parser.parse_args()

    started = utc()
    model = cpu_model()
    groups, total_l3 = inventory_l3()

    model_match = (
        "intel" in model.casefold()
        and TARGET_MODEL_RE.search(model) is not None
    )
    l3_match = total_l3 == TARGET_L3_BYTES
    target_match = model_match and l3_match
    hold_seconds = max(0, min(args.hold_seconds, 2700)) if target_match else 0

    reasons = []
    if not model_match:
        reasons.append("cpu_model_not_exact_target")
    if not l3_match:
        reasons.append("unique_visible_l3_not_exactly_480_mib")
    if target_match:
        reasons.append("exact_cpu_model_and_l3_match")

    report = {
        "schema": "matrixflow.xeon6975pc-acquisition.v1",
        "batch": args.batch,
        "worker_id": args.worker_id,
        "runner_name": os.getenv("RUNNER_NAME"),
        "runner_os": os.getenv("RUNNER_OS"),
        "runner_arch": os.getenv("RUNNER_ARCH"),
        "platform": platform.platform(),
        "cpu_model": model,
        "logical_cpus": os.cpu_count(),
        "probe_started_utc": started,
        "probe_finished_utc": utc(),
        "target": {
            "cpu_model": "Intel Xeon 6975P-C",
            "unique_visible_l3_mib": 480,
            "unique_visible_l3_bytes": TARGET_L3_BYTES,
        },
        "observed_unique_visible_l3_bytes": total_l3,
        "observed_unique_visible_l3_mib": round(total_l3 / MIB, 2),
        "l3_groups": groups,
        "model_match": model_match,
        "l3_match": l3_match,
        "target_match": target_match,
        "hold_seconds": hold_seconds,
        "reasons": reasons,
        "interpretation": (
            "Guest-visible VM cache topology only. A unique GitHub runner ID "
            "does not prove a dedicated physical host or physically independent L3."
        ),
    }

    pathlib.Path(args.output).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    print(
        "XEON_6975P_C_TARGET="
        + ("HIT" if target_match else "MISS")
        + f" L3_MIB={total_l3 / MIB:.2f} MODEL={model}"
    )

    output_path = os.getenv("GITHUB_OUTPUT")
    if output_path:
        with open(output_path, "a", encoding="utf-8") as stream:
            stream.write(f"target_match={'true' if target_match else 'false'}\n")
            stream.write(f"hold_seconds={hold_seconds}\n")

if __name__ == "__main__":
    main()

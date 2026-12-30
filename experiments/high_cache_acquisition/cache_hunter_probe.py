#!/usr/bin/env python3
"""Topology-aware, bounded L3 inventory for MatrixFlow Cache Hunter."""
import json, os, pathlib, platform, random, subprocess, time
from datetime import datetime, timezone

def utc():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")

def size_bytes(raw):
    if not raw:
        return None
    units = {"K": 1024, "M": 1024**2, "G": 1024**3}
    try:
        suffix = raw[-1].upper()
        return int(raw[:-1]) * units[suffix] if suffix in units else int(raw)
    except (ValueError, KeyError):
        return None

def read(path):
    try:
        return path.read_text().strip()
    except OSError:
        return None

def inventory():
    entries = {}
    root = pathlib.Path("/sys/devices/system/cpu")
    for cpu_cache in root.glob("cpu[0-9]*/cache/index*"):
        level = read(cpu_cache / "level")
        if level != "3":
            continue
        item = {
            "cpu_path": str(cpu_cache.parent.name),
            "index": cpu_cache.name,
            "level": level,
            "type": read(cpu_cache / "type"),
            "id": read(cpu_cache / "id"),
            "size_raw": read(cpu_cache / "size"),
            "size_bytes": size_bytes(read(cpu_cache / "size")),
            "shared_cpu_list": read(cpu_cache / "shared_cpu_list"),
        }
        # A cache index is repeated under each CPU that shares it. Preserve one
        # representative per visible shared group, retaining the raw identity.
        key = (item["level"], item["type"], item["id"],
               item["shared_cpu_list"], item["size_bytes"])
        entries.setdefault(key, item)
    groups = list(entries.values())
    return groups, sum(x["size_bytes"] or 0 for x in groups)

def bounded_probe(seconds):
    # Touch a modest buffer with deterministic pseudo-random offsets. This is a
    # functional probe, not a claim that the full L3 working set was resident.
    n = 8 * 1024 * 1024
    buf = bytearray(n)
    rng = random.Random(20261227)
    offsets = [rng.randrange(0, n) for _ in range(500_000)]
    start = time.perf_counter()
    rounds = 0
    while time.perf_counter() - start < seconds:
        acc = 0
        for i in offsets:
            acc ^= buf[i]
        rounds += 1
    return {"probe_seconds": round(time.perf_counter()-start, 3),
            "rounds": rounds, "touches_per_round": len(offsets)}

def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--worker-id", required=True)
    p.add_argument("--hold-seconds", type=int, default=45)
    p.add_argument("--min-l3-mib", type=int, default=256)
    p.add_argument("--output", default="report.json")
    a = p.parse_args()
    started = utc()
    groups, total = inventory()
    cpu = subprocess.run(["lscpu"], capture_output=True, text=True).stdout
    probe = bounded_probe(5)
    qualified = total >= a.min_l3_mib * 1024**2
    # Hold all candidate jobs for the same finite window so the Actions job
    # intervals can be intersected by the coordinator.
    time.sleep(max(0, min(a.hold_seconds, 120)))
    finished = utc()
    report = {
        "schema": "matrixflow.cache-hunter.candidate.v1",
        "worker_id": a.worker_id,
        "runner_name": os.getenv("RUNNER_NAME"),
        "runner_os": os.getenv("RUNNER_OS"),
        "runner_arch": os.getenv("RUNNER_ARCH"),
        "platform": platform.platform(),
        "cpu_model": next((x.split(":",1)[1].strip() for x in cpu.splitlines()
                           if x.startswith("Model name:")), "unknown"),
        "logical_cpus": os.cpu_count(),
        "started_utc": started,
        "finished_utc": finished,
        "l3_groups": groups,
        "unique_visible_l3_bytes": total,
        "unique_visible_l3_mib": round(total / 1024**2, 2),
        "min_l3_mib": a.min_l3_mib,
        "qualified": qualified,
        "probe": probe,
        "interpretation": "Guest-visible cache groups only; not proof of dedicated physical cache or cross-VM independence."
    }
    pathlib.Path(a.output).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    print(f"CACHE_HUNTER_QUALIFIED={str(qualified).lower()} L3_MIB={total/1024**2:.2f}")

if __name__ == "__main__":
    main()

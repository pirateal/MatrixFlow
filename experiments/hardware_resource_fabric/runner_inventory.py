#!/usr/bin/env python3
"""Bounded hardware inventory for ephemeral MatrixFlow Linux runners."""
# Survey revision: enumerate unique shared cache instances and TCP connect timings.
from __future__ import annotations
import glob, hashlib, json, os, platform, re, socket, subprocess, time
from pathlib import Path

def read(path, default=None):
    try:
        return Path(path).read_text().strip()
    except Exception:
        return default

def cmd(args, timeout=15):
    try:
        return subprocess.run(args, text=True, capture_output=True, timeout=timeout).stdout.strip()
    except Exception as exc:
        return f"UNAVAILABLE: {type(exc).__name__}: {exc}"

def size_bytes(text):
    match = re.match(r"([0-9]+)([KMG]?)", text or "0", re.I)
    if not match:
        return 0
    return int(match.group(1)) * {"K":1024, "M":1024**2, "G":1024**3}.get(match.group(2).upper(), 1)

cache_map = {}
for idx in sorted(glob.glob("/sys/devices/system/cpu/cpu[0-9]*/cache/index*")):
    try:
        level = int(read(idx + "/level", "0"))
        kind = read(idx + "/type")
        size = read(idx + "/size", "0")
        shared = read(idx + "/shared_cpu_list", "")
        key = (level, kind, shared)
        cache_map[key] = {
            "level": level, "type": kind, "size": size,
            "size_bytes": size_bytes(size),
            "line_bytes": int(read(idx + "/coherency_line_size", "0")),
            "ways": int(read(idx + "/ways_of_associativity", "0")),
            "shared_cpu_list": shared,
        }
    except Exception:
        pass
caches = sorted(cache_map.values(), key=lambda c: (c["level"], c["type"], c["shared_cpu_list"]))
l3 = [c for c in caches if c["level"] == 3 and c["type"] == "Unified"]

meminfo = {}
for line in read("/proc/meminfo", "").splitlines():
    p = line.split()
    if len(p) >= 2 and p[0].rstrip(":") in ("MemTotal", "MemAvailable", "SwapTotal"):
        meminfo[p[0].rstrip(":")] = int(p[1]) * 1024

connect = {}
for host, port in (("github.com", 443), ("api.cloudflare.com", 443), ("bootstrap1.petals.dev", 31337)):
    samples = []
    try:
        for _ in range(3):
            started = time.perf_counter()
            with socket.create_connection((host, port), timeout=4):
                pass
            samples.append(round((time.perf_counter() - started) * 1000, 2))
        connect[f"{host}:{port}"] = {"samples_ms": samples, "median_ms": sorted(samples)[len(samples)//2]}
    except Exception as exc:
        connect[f"{host}:{port}"] = {"samples_ms": samples, "error": f"{type(exc).__name__}: {exc}"}

hash_block = bytes(8 * 1024 * 1024)
hash_started = time.perf_counter()
hasher = hashlib.sha256()
for _ in range(8):
    hasher.update(hash_block)
hash_seconds = time.perf_counter() - hash_started
hash_probe = {"bytes": 64 * 1024 * 1024, "seconds": round(hash_seconds, 6), "mib_per_second": round(64 / hash_seconds, 2), "sha256": hasher.hexdigest()}

report = {
    "candidate": os.environ.get("CANDIDATE_ID", "manual"),
    "requested_arch": os.environ.get("REQUESTED_ARCH", platform.machine()),
    "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "os": platform.platform(),
    "cpu": {
        "architecture": platform.machine(),
        "logical_cpus": os.cpu_count(),
        "model": cmd(["bash", "-lc", "lscpu | awk -F: '/Model name/ {sub(/^[ \\t]+/, \"\", $2); print $2; exit}'"]),
        "vendor": cmd(["bash", "-lc", "lscpu | awk -F: '/Vendor ID/ {gsub(/^[ \\t]+/, \"\", $2); print $2; exit}'"]),
        "sockets": cmd(["bash", "-lc", "lscpu | awk -F: '/Socket\\(s\\)/ {gsub(/^[ \\t]+/, \"\", $2); print $2; exit}'"]),
        "cores_per_socket": cmd(["bash", "-lc", "lscpu | awk -F: '/Core\\(s\\) per socket/ {gsub(/^[ \\t]+/, \"\", $2); print $2; exit}'"]),
        "numa": cmd(["bash", "-lc", "lscpu | awk -F: '/NUMA node\\(s\\)/ {gsub(/^[ \\t]+/, \"\", $2); print $2; exit}'"]),
        "flags": cmd(["bash", "-lc", "lscpu | awk -F: '/Flags/ {print $2; exit}"])[:4000],
    },
    "cache": caches,
    "cache_summary": {
        "l3_unified_instance_count": len(l3),
        "l3_unified_total_bytes": sum(c["size_bytes"] for c in l3),
        "l3_unified_largest_instance_bytes": max([c["size_bytes"] for c in l3] or [0]),
    },
    "memory": {
        "meminfo_bytes": meminfo,
        "cgroup_max": read("/sys/fs/cgroup/memory.max"),
        "cgroup_current": read("/sys/fs/cgroup/memory.current"),
        "numa_nodes": cmd(["bash", "-lc", "numactl --hardware 2>/dev/null || true"]),
    },
    "storage": {
        "df": cmd(["bash", "-lc", "df -hT / /tmp"]),
        "lsblk": cmd(["bash", "-lc", "lsblk -b -o NAME,SIZE,TYPE,ROTA,MODEL,MOUNTPOINTS"]),
    },
    "network": {
        "interfaces": cmd(["bash", "-lc", "ip -brief address"]),
        "routes": cmd(["bash", "-lc", "ip route"]),
        "egress_ip": cmd(["bash", "-lc", "curl -4 -fsS --max-time 8 https://api.ipify.org || true"]),
        "tcp_connect_probes": connect,
    },
    "bounded_probes": {
        "disk_write": cmd(["bash", "-lc", "dd if=/dev/zero of=/tmp/mf-acq.bin bs=4M count=32 conv=fdatasync status=none && rm -f /tmp/mf-acq.bin && echo 128MiB-write-PASS"]),
        "sha256": hash_probe,
        "download_5mb": cmd(["bash", "-lc", "curl -4 -fsS --max-time 20 -o /dev/null -w 'bytes=%{size_download} seconds=%{time_total} bytes_per_sec=%{speed_download}' 'https://speed.cloudflare.com/__down?bytes=5000000' || true"], timeout=25),
    },
}
Path("inventory").mkdir(exist_ok=True)
Path("inventory/hardware.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
print(json.dumps(report, indent=2))

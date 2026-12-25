#!/usr/bin/env python3
"""Low-impact hardware and network inventory for a MatrixFlow worker."""
from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import socket
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path


def read(path: str) -> str:
    try:
        return Path(path).read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def run(args: list[str], timeout: float = 3.0) -> str:
    try:
        result = subprocess.run(args, check=False, capture_output=True, text=True, timeout=timeout)
        return result.stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return ""


def cpu_info() -> dict:
    lines = read("/proc/cpuinfo").splitlines()
    models = sorted({line.split(":", 1)[1].strip() for line in lines
                     if line.lower().startswith("model name") and ":" in line})
    sockets, cores = set(), set()
    socket_id = "0"
    for line in lines:
        key, sep, value = line.partition(":")
        if not sep:
            continue
        if key.lower() == "physical id":
            socket_id = value.strip()
            sockets.add(socket_id)
        elif key.lower() == "core id":
            cores.add((socket_id, value.strip()))
    try:
        affinity = sorted(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        affinity = []
    cpu_max = read("/sys/fs/cgroup/cpu.max")
    quota_vcpus = None
    parts = cpu_max.split()
    if len(parts) == 2 and parts[0] != "max":
        try:
            quota_vcpus = round(int(parts[0]) / int(parts[1]), 3)
        except (ValueError, ZeroDivisionError):
            pass
    return {
        "model": models[0] if models else platform.processor() or "unknown",
        "models_seen": models,
        "logical_processors_os": os.cpu_count(),
        "logical_processors_cpuset": len(affinity) if affinity else None,
        "cpuset_cpu_ids": affinity,
        "physical_sockets_seen": len(sockets) or None,
        "physical_cores_seen": len(cores) or None,
        "cgroup_v2_cpu_max": cpu_max or None,
        "cgroup_v2_cpu_quota_vcpus": quota_vcpus,
        "architecture": platform.machine(),
    }


def memory_info() -> dict:
    values = {}
    for line in read("/proc/meminfo").splitlines():
        key, sep, value = line.partition(":")
        parts = value.split()
        if sep and parts and parts[0].isdigit():
            values[key] = int(parts[0]) * (1024 if len(parts) > 1 and parts[1] == "kB" else 1)
    max_mem = read("/sys/fs/cgroup/memory.max")
    current_mem = read("/sys/fs/cgroup/memory.current")
    return {
        "host_mem_total_bytes": values.get("MemTotal"),
        "host_mem_available_bytes": values.get("MemAvailable"),
        "cgroup_v2_memory_limit_bytes": int(max_mem) if max_mem.isdigit() else None,
        "cgroup_v2_memory_current_bytes": int(current_mem) if current_mem.isdigit() else None,
    }


def network_info() -> dict:
    interfaces, routes = [], []
    raw = run(["ip", "-j", "-4", "address", "show"])
    if raw:
        try:
            for item in json.loads(raw):
                interfaces.append({
                    "name": item.get("ifname"),
                    "state": item.get("operstate"),
                    "ipv4": [addr.get("local") for addr in item.get("addr_info", [])
                             if addr.get("family") == "inet" and addr.get("scope") != "host"],
                })
        except (TypeError, json.JSONDecodeError):
            pass
    raw_routes = run(["ip", "-j", "route", "show", "default"])
    if raw_routes:
        try:
            routes = json.loads(raw_routes)
        except json.JSONDecodeError:
            pass
    return {"interfaces": interfaces, "default_routes": routes}


def public_ip() -> dict:
    for url in ("https://api.ipify.org", "https://ifconfig.me/ip"):
        try:
            with urllib.request.urlopen(url, timeout=5) as response:
                address = response.read(128).decode("ascii", "replace").strip()
            socket.inet_aton(address)
            return {"address": address, "source": url, "ok": True}
        except Exception as exc:
            last_error = type(exc).__name__
    return {"address": None, "ok": False, "error": locals().get("last_error", "unavailable")}


def internet_probe() -> dict:
    result = {"dns_github": False, "tcp_github_443": False, "https_github_status": None}
    try:
        socket.getaddrinfo("github.com", 443, socket.AF_INET, socket.SOCK_STREAM)
        result["dns_github"] = True
    except OSError as exc:
        result["dns_error"] = type(exc).__name__
    try:
        start = time.perf_counter()
        with socket.create_connection(("github.com", 443), timeout=4):
            result["tcp_github_443"] = True
            result["tcp_connect_ms"] = round((time.perf_counter() - start) * 1000, 2)
    except OSError as exc:
        result["tcp_error"] = type(exc).__name__
    try:
        request = urllib.request.Request("https://github.com/", method="HEAD")
        with urllib.request.urlopen(request, timeout=7) as response:
            result["https_github_status"] = response.status
    except urllib.error.HTTPError as exc:
        result["https_github_status"] = exc.code
    except Exception as exc:
        result["https_error"] = type(exc).__name__
    return result


def gateway_probe(url: str | None) -> dict | None:
    if not url:
        return None
    endpoint = url.rstrip("/") + "/health"
    start = time.perf_counter()
    try:
        with urllib.request.urlopen(endpoint, timeout=7) as response:
            body = json.loads(response.read(4096).decode("utf-8"))
            return {
                "url": endpoint,
                "http_status": response.status,
                "ok": body.get("ok") is True,
                "round_trip_ms": round((time.perf_counter() - start) * 1000, 2),
            }
    except Exception as exc:
        return {
            "url": endpoint,
            "ok": False,
            "error": type(exc).__name__,
            "round_trip_ms": round((time.perf_counter() - start) * 1000, 2),
        }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker-id", required=True)
    parser.add_argument("--gateway-url")
    parser.add_argument("--output")
    args = parser.parse_args()
    disk = shutil.disk_usage("/")
    thread_env = {name: os.environ.get(name) for name in (
        "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"
    )}
    report = {
        "worker_id": args.worker_id,
        "hostname": socket.gethostname(),
        "runner_name": os.environ.get("RUNNER_NAME"),
        "runner_os": os.environ.get("RUNNER_OS"),
        "runner_arch": os.environ.get("RUNNER_ARCH"),
        "os": platform.platform(),
        "cpu": cpu_info(),
        "memory": memory_info(),
        "root_storage": {"total_bytes": disk.total, "used_bytes": disk.used, "free_bytes": disk.free},
        "network": network_info(),
        "public_egress_ipv4": public_ip(),
        "internet": internet_probe(),
        "gateway_health": gateway_probe(args.gateway_url),
        "thread_environment": thread_env,
        "probe_is_lightweight": True,
    }
    encoded = json.dumps(report, sort_keys=True, separators=(",", ":"))
    print("MATRIXFLOW_WORKER_PROBE_JSON=" + encoded)
    if args.output:
        Path(args.output).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

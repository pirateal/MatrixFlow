#!/usr/bin/env python3
"""MatrixFlow Hardware Resource Fabric: unprivileged Linux worker discovery."""
from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shutil
import socket
import subprocess
import tempfile
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from statistics import median
from typing import Any


def run_command(command: list[str], timeout: float = 8.0) -> dict[str, Any]:
    try:
        result = subprocess.run(command, text=True, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, timeout=timeout, check=False)
        return {"available": True, "returncode": result.returncode,
                "stdout": result.stdout.strip(), "stderr": result.stderr.strip()}
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"available": False, "error": str(exc), "stdout": "", "stderr": ""}


def size_bytes(value: str) -> int | None:
    match = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*([KMGTP])?(?:i?B)?\s*", value, re.I)
    if not match:
        return None
    scale = {"": 1, "K": 1024, "M": 1024**2, "G": 1024**3,
             "T": 1024**4, "P": 1024**5}
    return int(float(match.group(1)) * scale[(match.group(2) or "").upper()])


def parse_cpuinfo(text: str, architecture: str | None = None) -> dict[str, Any]:
    records: list[dict[str, str]] = []
    for block in re.split(r"\n\s*\n", text.strip()):
        record: dict[str, str] = {}
        for line in block.splitlines():
            if ":" in line:
                key, value = line.split(":", 1)
                record[key.strip()] = value.strip()
        if record:
            records.append(record)
    if not records:
        return {"architecture": architecture or platform.machine(), "model_name": None,
                "vendor": None, "logical_cpus": None, "visible_physical_cores": None,
                "visible_sockets": None, "flags": [], "features": {}}

    first = records[0]
    flags = set(first.get("flags", first.get("Features", "")).split())
    core_ids: set[tuple[str, str]] = set()
    socket_ids: set[str] = set()
    topology_records = 0
    for record in records:
        socket_id = record.get("physical id")
        core_id = record.get("core id")
        if socket_id is not None:
            socket_ids.add(socket_id)
        if socket_id is not None and core_id is not None:
            core_ids.add((socket_id, core_id))
            topology_records += 1
    feature_names = ("avx", "avx2", "avx512f", "avx512_vnni", "avx_vnni",
                     "sse4_2", "aes", "sha_ni", "neon", "asimd", "sve", "sve2",
                     "atomics", "crc32", "dotprod", "i8mm")
    return {
        "architecture": architecture or platform.machine(),
        "model_name": first.get("model name") or first.get("Processor") or first.get("Model"),
        "vendor": first.get("vendor_id") or first.get("CPU implementer")
                  or first.get("Hardware") or first.get("Vendor"),
        "cpu_family": first.get("cpu family") or first.get("CPU architecture"),
        "model": first.get("model") or first.get("CPU part"),
        "stepping": first.get("stepping"),
        "logical_cpus": len(records),
        "visible_physical_cores": len(core_ids) if topology_records == len(records) else None,
        "visible_sockets": len(socket_ids) if socket_ids else None,
        "flags": sorted(flags),
        "features": {name: name in flags for name in feature_names},
    }



def parse_lscpu_summary(result: dict[str, Any]) -> dict[str, Any]:
    """Extract guest-visible topology/model fields from lscpu -J."""
    if result.get("returncode") != 0 or not result.get("stdout"):
        return {}
    try:
        rows = json.loads(result["stdout"]).get("lscpu", [])
        fields = {
            str(row.get("field", "")).rstrip(":"): str(row.get("data", "")).strip()
            for row in rows
        }
    except (json.JSONDecodeError, TypeError, AttributeError):
        return {}

    def integer(name: str) -> int | None:
        try:
            return int(fields[name].split()[0])
        except (KeyError, ValueError, IndexError):
            return None

    cores_per_socket = integer("Core(s) per socket")
    sockets = integer("Socket(s)")
    visible_cores = (
        cores_per_socket * sockets
        if cores_per_socket is not None and sockets is not None else None
    )
    feature_flags = set(fields.get("Flags", "").split())
    return {
        "model_name": fields.get("Model name") or None,
        "vendor": fields.get("Vendor ID") or fields.get("Vendor") or None,
        "visible_physical_cores": visible_cores,
        "visible_sockets": sockets,
        "threads_per_core": integer("Thread(s) per core"),
        "max_mhz": fields.get("CPU max MHz"),
        "features": feature_flags,
    }


def parse_meminfo(text: str) -> dict[str, int]:
    result: dict[str, int] = {}
    for line in text.splitlines():
        match = re.match(r"^([A-Za-z_()]+):\s+(\d+)\s+kB", line)
        if match:
            result[match.group(1)] = int(match.group(2)) * 1024
    return result


def read_cache_topology(sys_root: Path = Path("/sys")) -> list[dict[str, Any]]:
    unique: dict[tuple[Any, ...], dict[str, Any]] = {}
    for index in (sys_root / "devices/system/cpu").glob("cpu[0-9]*/cache/index*"):
        try:
            level = int((index / "level").read_text().strip())
            cache_type = (index / "type").read_text().strip()
            raw_size = (index / "size").read_text().strip()
            shared = (index / "shared_cpu_list").read_text().strip()
            line_bytes = int((index / "coherency_line_size").read_text().strip())
            ways = int((index / "ways_of_associativity").read_text().strip())
            cache_id = (index / "id").read_text().strip() if (index / "id").exists() else None
        except (OSError, ValueError):
            continue
        record = {"level": level, "type": cache_type, "size_bytes": size_bytes(raw_size),
                  "shared_cpu_list": shared, "line_bytes": line_bytes,
                  "ways": ways, "cache_id": cache_id}
        key = tuple(record.get(k) for k in
                    ("level", "type", "size_bytes", "shared_cpu_list",
                     "line_bytes", "ways", "cache_id"))
        unique[key] = record
    return sorted(unique.values(), key=lambda x:
                  (x["level"], x["type"], str(x["shared_cpu_list"]), x["size_bytes"] or 0))


def read_numa(sys_root: Path = Path("/sys")) -> list[dict[str, Any]]:
    nodes: list[dict[str, Any]] = []
    for node in sorted((sys_root / "devices/system/node").glob("node[0-9]*")):
        item: dict[str, Any] = {"node": node.name}
        try:
            item["cpulist"] = (node / "cpulist").read_text().strip()
        except OSError:
            item["cpulist"] = None
        try:
            raw = (node / "meminfo").read_text()
            raw = re.sub(r"Node\s+\d+\s+", "", raw)
            item["memory_bytes"] = parse_meminfo(raw).get("MemTotal")
        except OSError:
            item["memory_bytes"] = None
        nodes.append(item)
    return nodes


def collect_network_interfaces(sys_root: Path = Path("/sys")) -> list[dict[str, Any]]:
    interfaces: list[dict[str, Any]] = []
    for item in sorted((sys_root / "class/net").glob("*")):
        if item.name == "lo":
            continue
        record: dict[str, Any] = {"name": item.name,
                                  "guest_visible_device": (item / "device").exists()}
        for field in ("operstate", "mtu", "address", "speed", "duplex"):
            try:
                value: Any = (item / field).read_text().strip()
                if field in ("mtu", "speed"):
                    try:
                        value = int(value)
                    except ValueError:
                        pass
                record[field] = value
            except OSError:
                record[field] = None
        interfaces.append(record)
    return interfaces


def tcp_probe(host: str, port: int = 443, samples: int = 3) -> dict[str, Any]:
    timings: list[float] = []
    errors: list[str] = []
    for _ in range(samples):
        start = time.perf_counter()
        try:
            with socket.create_connection((host, port), timeout=4.0):
                timings.append((time.perf_counter() - start) * 1000.0)
        except OSError as exc:
            errors.append(str(exc))
    return {"host": host, "port": port, "samples_ms": timings,
            "median_ms": median(timings) if timings else None,
            "min_ms": min(timings) if timings else None, "errors": errors}


def download_probe(url: str | None) -> dict[str, Any] | None:
    if not url:
        return None
    start = time.perf_counter()
    total = 0
    try:
        request = urllib.request.Request(url, headers={"User-Agent": "MatrixFlow-MHRF/1.0"})
        with urllib.request.urlopen(request, timeout=25) as response:
            status = getattr(response, "status", None)
            while total < 5 * 1024 * 1024:
                chunk = response.read(min(256 * 1024, 5 * 1024 * 1024 - total))
                if not chunk:
                    break
                total += len(chunk)
        elapsed = max(time.perf_counter() - start, 1e-9)
        return {"url_host": urllib.parse.urlparse(url).hostname, "http_status": status,
                "bytes_received": total, "elapsed_seconds": elapsed,
                "throughput_mbps": total * 8.0 / elapsed / 1e6,
                "measurement": "single external HTTPS download; not worker-to-worker bandwidth"}
    except Exception as exc:
        return {"error": str(exc), "bytes_received": total}


def disk_probe(directory: Path | None = None, size_mib: int = 16) -> dict[str, Any]:
    base = directory or Path.cwd()
    payload = bytes(range(256)) * 4096
    total_bytes = size_mib * 1024 * 1024
    try:
        with tempfile.TemporaryDirectory(prefix=".mhrf-disk-", dir=str(base)) as temp_dir:
            path = Path(temp_dir) / "sequential.bin"
            write_start = time.perf_counter()
            with path.open("wb", buffering=0) as handle:
                remaining = total_bytes
                while remaining:
                    block = payload[:min(len(payload), remaining)]
                    handle.write(block)
                    remaining -= len(block)
                os.fsync(handle.fileno())
            write_seconds = max(time.perf_counter() - write_start, 1e-9)

            fd = os.open(path, os.O_RDONLY)
            read_start = time.perf_counter()
            read_bytes = 0
            try:
                if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
                    try:
                        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                    except OSError:
                        pass
                while True:
                    chunk = os.read(fd, 1024 * 1024)
                    if not chunk:
                        break
                    read_bytes += len(chunk)
            finally:
                os.close(fd)
            read_seconds = max(time.perf_counter() - read_start, 1e-9)
            return {
                "path": str(base), "sample_bytes": total_bytes,
                "write_seconds_including_fsync": write_seconds,
                "write_mib_s": total_bytes / (1024**2) / write_seconds,
                "read_seconds": read_seconds,
                "read_mib_s": read_bytes / (1024**2) / read_seconds,
                "read_bytes": read_bytes,
                "read_cache_note": "best-effort DONTNEED advice; page-cache effects may remain",
            }
    except Exception as exc:
        return {"path": str(base), "error": str(exc), "sample_bytes": total_bytes}


def command_json(command: list[str], timeout: float = 10.0) -> Any:
    result = run_command(command, timeout)
    if result.get("returncode") == 0:
        try:
            return json.loads(result["stdout"])
        except json.JSONDecodeError:
            return {"parse_error": True, "raw": result["stdout"]}
    return {"available": False, "error": result.get("stderr") or result.get("error")}


def collect_profile(args: argparse.Namespace) -> int:
    errors: list[str] = []
    cpu_text = ""
    try:
        cpu_text = Path("/proc/cpuinfo").read_text(errors="replace")
        cpu = parse_cpuinfo(cpu_text)
    except OSError as exc:
        cpu = parse_cpuinfo("")
        errors.append(f"cpuinfo: {exc}")
    try:
        meminfo = parse_meminfo(Path("/proc/meminfo").read_text(errors="replace"))
    except OSError as exc:
        meminfo = {}
        errors.append(f"meminfo: {exc}")

    caches = read_cache_topology()
    lscpu = run_command(["lscpu", "-J"])
    lscpu_summary = parse_lscpu_summary(lscpu)
    for field in ("model_name", "vendor", "visible_physical_cores", "visible_sockets"):
        if lscpu_summary.get(field) is not None:
            cpu[field] = lscpu_summary[field]
    cpu["lscpu_topology"] = {
        key: value for key, value in lscpu_summary.items() if key != "features"
    }
    if lscpu_summary.get("features"):
        feature_names = set((cpu.get("flags") or [])) | lscpu_summary["features"]
        cpu["flags"] = sorted(feature_names)
        for feature in ("avx", "avx2", "avx512f", "avx512_vnni", "avx_vnni",
                        "sse4_2", "aes", "sha_ni", "neon", "asimd", "sve", "sve2",
                        "atomics", "crc32", "dotprod", "i8mm"):
            cpu.setdefault("features", {})[feature] = feature in feature_names
    lscpu_extended = run_command(["lscpu", "-e=CPU,CORE,SOCKET,NODE,CACHE,ONLINE"])
    lsblk = command_json(["lsblk", "-J", "-b",
                          "-o", "NAME,TYPE,SIZE,ROTA,RO,TRAN,FSTYPE,MOUNTPOINTS,MODEL"])
    findmnt = command_json(["findmnt", "--json", "--output", "TARGET,SOURCE,FSTYPE,OPTIONS"])
    df = run_command(["df", "-B1", "-P", str(Path.cwd())])
    ip_addr = command_json(["ip", "-j", "addr"])
    ip_route = run_command(["ip", "route", "get", "1.1.1.1"])
    interfaces = collect_network_interfaces()
    rdma_links = run_command(["rdma", "link"])
    ibv_devices = run_command(["ibv_devinfo", "-l"])
    infiniband = sorted(p.name for p in Path("/sys/class/infiniband").glob("*"))
    nvidia = run_command(["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                          "--format=csv,noheader"])
    lspci = run_command(["lspci", "-nn"])

    benchmark: dict[str, Any] | None = None
    if args.benchmark:
        result = run_command([args.benchmark, "--duration-ms", str(args.duration_ms),
                              "--memory-mib", str(args.memory_mib)],
                             timeout=max(20.0, args.duration_ms / 1000.0 * 4.0 + 10.0))
        if result.get("returncode") == 0:
            try:
                benchmark = json.loads(result["stdout"])
            except json.JSONDecodeError as exc:
                errors.append(f"benchmark JSON: {exc}")
        else:
            errors.append(f"benchmark: {result.get('stderr') or result.get('error')}")

    network = {
        "interfaces": interfaces, "ip_addr": ip_addr,
        "default_route_probe": ip_route.get("stdout"),
        "tcp_443": [tcp_probe("github.com"), tcp_probe("raw.githubusercontent.com")],
        "external_download": download_probe(args.download_url),
        "rdma_link_command": rdma_links, "ibv_devinfo_command": ibv_devices,
        "visible_infiniband_devices": infiniband,
        "note": "Runner egress/interface observations only; not a worker-to-worker path test.",
    }
    try:
        workspace = shutil.disk_usage(Path.cwd())
        workspace_usage = {"total_bytes": workspace.total, "used_bytes": workspace.used,
                           "free_bytes": workspace.free}
    except OSError as exc:
        workspace_usage = None
        errors.append(f"workspace disk usage: {exc}")
    try:
        root = shutil.disk_usage("/")
        root_usage = {"total_bytes": root.total, "used_bytes": root.used, "free_bytes": root.free}
    except OSError:
        root_usage = None

    profile = {
        "schema_version": "mhrf.hardware-profile.v1",
        "worker_key": f"{args.runner_label}:{args.candidate}",
        "candidate_id": args.candidate, "runner_label": args.runner_label,
        "captured_utc": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "os": platform.platform(), "system": platform.system(),
            "release": platform.release(), "architecture": platform.machine(),
            "python": platform.python_version(), "runner_name": os.environ.get("RUNNER_NAME"),
            "github_run_id": os.environ.get("GITHUB_RUN_ID"),
            "github_sha": os.environ.get("GITHUB_SHA"),
            "virtualization_hint": run_command(["systemd-detect-virt"]),
        },
        "cpu": cpu,
        "cache": {
            "topology": caches,
            "l2_bytes_guest_visible": sum(x["size_bytes"] or 0 for x in caches if x["level"] == 2),
            "l3_bytes_guest_visible": sum(x["size_bytes"] or 0 for x in caches if x["level"] == 3),
            "lscpu_json": lscpu, "lscpu_extended": lscpu_extended,
        },
        "memory": {
            "meminfo_bytes": meminfo, "total_bytes": meminfo.get("MemTotal"),
            "available_bytes": meminfo.get("MemAvailable"),
            "swap_total_bytes": meminfo.get("SwapTotal"),
            "numa_nodes": read_numa(), "benchmark": benchmark,
        },
        "storage": {
            "block_devices": lsblk, "mounts": findmnt, "workspace_df": df.get("stdout"),
            "workspace_usage": workspace_usage, "root_usage": root_usage,
            "sequential_io_benchmark": disk_probe(),
        },
        "network": network,
        "accelerators": {"nvidia_smi": nvidia, "lspci": lspci},
        "measurement_notes": {
            "scope": "guest-visible virtual machine/container resources",
            "cache": "sysfs cache instances are deduplicated; totals are guest-visible",
            "physical_hardware": "guest CPU/socket/cache observations do not prove host topology or exclusive ownership",
            "storage": "device names/models may be virtualized; disk test uses a bounded temporary file",
            "memory": "bandwidth is a bounded local working-set measurement, not a DIMM rating",
        },
        "errors": errors,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(profile, indent=2, sort_keys=True) + "\n")
    if args.raw_output:
        raw = Path(args.raw_output)
        raw.parent.mkdir(parents=True, exist_ok=True)
        raw.write_text("### /proc/cpuinfo\n" + cpu_text + "\n\n### lscpu -J\n"
                       + str(lscpu.get("stdout", "")) + "\n\n### lscpu -e\n"
                       + str(lscpu_extended.get("stdout", "")) + "\n")
    print(f"MHRF_PROFILE=PASS worker={profile['worker_key']} "
          f"arch={cpu.get('architecture')} cpu={cpu.get('model_name')} "
          f"logical={cpu.get('logical_cpus')} ram_bytes={profile['memory']['total_bytes']} "
          f"l3_bytes={profile['cache']['l3_bytes_guest_visible']} errors={len(errors)}")
    return 0


def self_test() -> int:
    sample = """processor : 0
vendor_id : GenuineIntel
model name : Example Xeon
physical id : 0
core id : 0
flags : fpu avx avx2 aes

processor : 1
vendor_id : GenuineIntel
model name : Example Xeon
physical id : 0
core id : 1
flags : fpu avx avx2 aes
"""
    cpu = parse_cpuinfo(sample, "x86_64")
    assert cpu["logical_cpus"] == 2 and cpu["visible_physical_cores"] == 2
    assert cpu["features"]["avx2"] is True
    assert parse_meminfo("MemTotal: 1024000 kB")["MemTotal"] == 1024000 * 1024
    assert size_bytes("480MiB") == 480 * 1024 * 1024
    assert size_bytes("2G") == 2 * 1024**3
    assert size_bytes("unknown") is None
    print("MHRF_PROBE_SELFTEST=PASS")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    collect = sub.add_parser("collect")
    collect.add_argument("--candidate", type=int, required=True)
    collect.add_argument("--runner-label", required=True)
    collect.add_argument("--output", required=True)
    collect.add_argument("--raw-output")
    collect.add_argument("--benchmark")
    collect.add_argument("--duration-ms", type=int, default=300)
    collect.add_argument("--memory-mib", type=int, default=64)
    collect.add_argument("--download-url")
    collect.set_defaults(func=collect_profile)
    test = sub.add_parser("self-test")
    test.set_defaults(func=lambda _args: self_test())
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())

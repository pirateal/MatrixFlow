#!/usr/bin/env python3
"""Aggregate MHRF worker profiles into JSON, CSV and Markdown reports."""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import median
from typing import Any


def load_profiles(root: Path) -> list[dict[str, Any]]:
    profiles: list[dict[str, Any]] = []
    for path in sorted(root.rglob("profile.json")):
        try:
            profile = json.loads(path.read_text())
            if profile.get("schema_version") == "mhrf.hardware-profile.v1":
                profile["_artifact_path"] = str(path)
                profiles.append(profile)
        except (OSError, json.JSONDecodeError):
            continue
    return profiles


def flatten_profile(profile: dict[str, Any]) -> dict[str, Any]:
    cpu = profile.get("cpu") or {}
    memory = profile.get("memory") or {}
    mem_bench = memory.get("benchmark") or {}
    cache = profile.get("cache") or {}
    storage = profile.get("storage") or {}
    io_bench = storage.get("sequential_io_benchmark") or {}
    network = profile.get("network") or {}
    tcp = network.get("tcp_443") or []
    download = network.get("external_download") or {}

    def metric(host: str) -> Any:
        for result in tcp:
            if result.get("host") == host:
                return result.get("median_ms")
        return None

    usage = storage.get("workspace_usage") or {}
    return {
        "worker_key": profile.get("worker_key"),
        "candidate_id": profile.get("candidate_id"),
        "runner_label": profile.get("runner_label"),
        "architecture": cpu.get("architecture"),
        "cpu_vendor": cpu.get("vendor"),
        "cpu_model": cpu.get("model_name"),
        "logical_cpus": cpu.get("logical_cpus"),
        "visible_physical_cores": cpu.get("visible_physical_cores"),
        "visible_sockets": cpu.get("visible_sockets"),
        "avx2": (cpu.get("features") or {}).get("avx2"),
        "avx512f": (cpu.get("features") or {}).get("avx512f"),
        "neon_or_asimd": bool((cpu.get("features") or {}).get("neon")
                              or (cpu.get("features") or {}).get("asimd")),
        "ram_total_gib": memory.get("total_bytes") / (1024**3)
                         if memory.get("total_bytes") else None,
        "ram_available_gib": memory.get("available_bytes") / (1024**3)
                             if memory.get("available_bytes") else None,
        "l2_mib_guest_visible": (cache.get("l2_bytes_guest_visible") or 0) / (1024**2),
        "l3_mib_guest_visible": (cache.get("l3_bytes_guest_visible") or 0) / (1024**2),
        "memory_read_gbs": mem_bench.get("memory_read_gbs"),
        "memory_write_gbs": mem_bench.get("memory_write_gbs"),
        "cpu_integer_miter_s": mem_bench.get("cpu_integer_miter_s"),
        "workspace_disk_total_gib": usage.get("total_bytes") / (1024**3)
                                    if usage.get("total_bytes") else None,
        "workspace_disk_free_gib": usage.get("free_bytes") / (1024**3)
                                   if usage.get("free_bytes") else None,
        "disk_write_mib_s": io_bench.get("write_mib_s"),
        "disk_read_mib_s": io_bench.get("read_mib_s"),
        "github_tcp_connect_dns_ms": metric("github.com"),
        "raw_github_tcp_connect_dns_ms": metric("raw.githubusercontent.com"),
        "external_download_mbps": download.get("throughput_mbps"),
        "rdma_devices_visible": len(network.get("visible_infiniband_devices") or []),
        "errors": len(profile.get("errors") or []),
        "captured_utc": profile.get("captured_utc"),
    }


def fmt(value: Any, digits: int = 2) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, (int, float)):
        return f"{value:.{digits}f}"
    return str(value).replace("|", "\\|").replace("\n", " ")


def build_report(profiles: list[dict[str, Any]], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = [flatten_profile(p) for p in profiles]
    rows.sort(key=lambda r: (str(r.get("runner_label")), int(r.get("candidate_id") or -1)))

    fields = list(rows[0].keys()) if rows else [
        "worker_key", "candidate_id", "runner_label", "architecture", "cpu_model"
    ]
    with (out_dir / "hardware-capabilities.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    (out_dir / "hardware-inventory.json").write_text(
        json.dumps({"schema_version": "mhrf.inventory.v1", "profiles": profiles},
                   indent=2) + "\n"
    )

    arch_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    cpu_groups: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        arch_groups[str(row.get("architecture") or "unknown")].append(row)
        cpu_groups[(str(row.get("runner_label") or "unknown"),
                    str(row.get("architecture") or "unknown"),
                    str(row.get("cpu_model") or "unknown"))].append(row)

    lines = [
        "# MatrixFlow Hardware Resource Fabric",
        "## Phase 1 — 144-candidate hardware discovery",
        "",
        f"- Profiles received: **{len(rows)}**",
        f"- Distinct CPU model/runner/architecture groups: **{len(cpu_groups)}**",
        f"- Architectures observed: **{', '.join(sorted(arch_groups)) if arch_groups else 'none'}**",
        "",
        "## Architecture summary",
        "",
        "| Architecture | Profiles | Median logical CPUs | Median RAM (GiB) | Median L3 (MiB, guest-visible) | Median memory read (GB/s) |",
        "|---|---:|---:|---:|---:|---:|",
    ]

    def med(group: list[dict[str, Any]], field: str) -> Any:
        values = [row[field] for row in group
                  if isinstance(row.get(field), (int, float)) and not isinstance(row.get(field), bool)]
        return median(values) if values else None

    for arch, group in sorted(arch_groups.items()):
        lines.append(
            f"| {arch} | {len(group)} | {fmt(med(group, 'logical_cpus'))} | "
            f"{fmt(med(group, 'ram_total_gib'))} | {fmt(med(group, 'l3_mib_guest_visible'))} | "
            f"{fmt(med(group, 'memory_read_gbs'))} |"
        )

    lines.extend([
        "",
        "## Hardware class summary",
        "",
        "| Runner label | Architecture | CPU model visible to guest | Samples | Median logical CPUs | Median RAM GiB | Median L3 MiB | Median CPU integer Miter/s |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ])
    for (label, arch, model), group in sorted(cpu_groups.items()):
        lines.append(
            f"| {label} | {arch} | {model} | {len(group)} | "
            f"{fmt(med(group, 'logical_cpus'))} | {fmt(med(group, 'ram_total_gib'))} | "
            f"{fmt(med(group, 'l3_mib_guest_visible'))} | "
            f"{fmt(med(group, 'cpu_integer_miter_s'))} |"
        )

    lines.extend([
        "",
        "## Candidate-level measurements",
        "",
        "| Worker | CPU | Logical CPUs | RAM GiB | L3 MiB | Read GB/s | Write GB/s | Disk write MiB/s | Disk read MiB/s | GitHub TCP connect incl. DNS ms | Raw GitHub TCP connect incl. DNS ms | Egress Mbps | Visible RDMA devices |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for row in rows:
        lines.append(
            f"| {row['worker_key']} | {row['cpu_model'] or 'n/a'} | {fmt(row['logical_cpus'], 0)} | "
            f"{fmt(row['ram_total_gib'])} | {fmt(row['l3_mib_guest_visible'])} | "
            f"{fmt(row['memory_read_gbs'])} | {fmt(row['memory_write_gbs'])} | "
            f"{fmt(row['disk_write_mib_s'])} | {fmt(row['disk_read_mib_s'])} | "
            f"{fmt(row['github_tcp_connect_dns_ms'])} | {fmt(row['raw_github_tcp_connect_dns_ms'])} | "
            f"{fmt(row['external_download_mbps'])} | {fmt(row['rdma_devices_visible'], 0)} |"
        )

    lines.extend([
        "",
        "## Interpretation and limits",
        "",
        "- These are **measured guest-visible VM/container resources**, not proof of physical server specifications.",
        "- CPU model strings, visible socket counts and cache topology can be virtualized. They do not prove physical host placement or exclusive cache ownership.",
        "- RAM bandwidth is measured by the same bounded portable working-set benchmark; it is not a DIMM vendor rating.",
        "- Disk throughput is a temporary sequential-file test. Read results may still be influenced by page cache; device identity may be virtualized.",
        "- Network results are runner-side interface inventory, TCP connect timings that include DNS lookup overhead, and one external HTTPS download. They are **not** pure RTT or worker-to-worker bandwidth/RDMA validation.",
        "- A missing value means unavailable or unmeasured, not zero capability. Inspect each full worker JSON profile and its errors field.",
        "- GitHub-hosted workers are ephemeral. This report is a resource-discovery sample, not a persistent shared-memory or shared-storage pool.",
        "",
        "## Files",
        "",
        "- hardware-capabilities.csv — flat table for sorting and comparison.",
        "- hardware-inventory.json — complete worker profiles, including cache topology, NUMA, block devices, mounts, interfaces and command output.",
        "",
    ])
    (out_dir / "MHRF_PHASE1_DISCOVERY.md").write_text("\n".join(lines))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    profiles = load_profiles(Path(args.input))
    build_report(profiles, Path(args.output))
    print(f"MHRF_AGGREGATE=PASS profiles={len(profiles)} output={args.output}")
    if not profiles:
        print("Warning: no valid profiles were found.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

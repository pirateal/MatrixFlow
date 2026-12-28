#!/usr/bin/env python3
"""Aggregate x86-64 and ARM64 MACA results into a hardware policy registry snapshot."""
import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path


def load_report(path, expected_arch):
    with open(path, encoding="utf-8") as handle:
        report = json.load(handle)
    if not report.get("all_exact"):
        raise SystemExit(f"{expected_arch}: exact correctness gate failed")
    hardware = report["hardware_profile"]
    actual_arch = hardware.get("cpu", {}).get("architecture", "unknown")
    if expected_arch == "arm64" and actual_arch not in ("aarch64", "arm64"):
        raise SystemExit(f"Expected ARM64 report, got {actual_arch}")
    if expected_arch == "x86_64" and actual_arch != "x86_64":
        raise SystemExit(f"Expected x86_64 report, got {actual_arch}")
    return report


def summarize(report):
    hardware = report["hardware_profile"]
    cpu = hardware.get("cpu", {})
    workloads = {}
    for item in report["workloads"]:
        name = item["name"]
        ai = item["ai_proposal"]
        row = item["fp4_row_major"]
        lattice = item["fp4_lattice4d"]
        workloads[name] = {
            "shape": item["shape"],
            "working_set_bytes": item["working_set_bytes"],
            "ai_proposed_tile": ai["tile"],
            "ai_matches": {
                "int8": ai["matched_int8_winner"],
                "row_fp4": ai["matched_row_fp4_winner"],
                "lattice4d_fp4": ai["matched_lattice4d_winner"]
            },
            "measured_policy": {
                "int8_tile": item["int8"]["winner_tile"],
                "row_fp4_tile": row["winner_tile"],
                "lattice4d_fp4_tile": lattice["winner_tile"]
            },
            "median_ms": {
                "int8": item["int8"]["winner_median_ms"],
                "row_fp4": row["winner_median_ms"],
                "lattice4d_fp4": lattice["winner_median_ms"],
                "numpy_int32": item["dense_numpy_int32"]["median_ms"]
            },
            "lattice4d_vs_row_fp4_percent": lattice["winner_vs_row_major_percent"],
            "fp4_input_storage_reduction_percent": lattice["input_bytes"]["storage_reduction_percent"],
            "lattice4d_within_5_percent_of_row_fp4": abs(lattice["winner_vs_row_major_percent"]) <= 5.0
        }
    return {
        "architecture": cpu.get("architecture", "unknown"),
        "cpu_model": cpu.get("model", "unknown"),
        "logical_cpus": cpu.get("logical_cpus"),
        "cache": cpu.get("cache", []),
        "memory": hardware.get("memory", {}),
        "storage": hardware.get("storage", {}),
        "network_interfaces": hardware.get("network_interfaces", []),
        "temperature_sensors": hardware.get("temperature_sensors", []),
        "workloads": workloads
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--x86", required=True)
    parser.add_argument("--arm", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    x86 = load_report(args.x86, "x86_64")
    arm = load_report(args.arm, "arm64")
    hosts = {
        "x86_64": summarize(x86),
        "arm64": summarize(arm)
    }
    workload_names = list(hosts["x86_64"]["workloads"])
    comparison = {}
    for name in workload_names:
        comparison[name] = {
            arch: hosts[arch]["workloads"][name]["measured_policy"]
            for arch in hosts
        }
    registry = {
        "schema_version": 1,
        "registry_type": "maca_hardware_policy_snapshot",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "workflow_run_id": os.environ.get("GITHUB_RUN_ID", "local"),
        "commit_sha": os.environ.get("GITHUB_SHA", "unknown"),
        "validation": {
            "x86_64_exact": x86["all_exact"],
            "arm64_exact": arm["all_exact"],
            "cross_architecture_reports": 2,
            "benchmark_repeats_per_candidate": x86.get("repeats_per_candidate")
        },
        "hosts": hosts,
        "cross_architecture_tile_policy": comparison,
        "limitations": [
            "Runner profiles describe guest-visible resources, not guaranteed physical host topology.",
            "Cache-fit categories are estimates based on reported cache capacity.",
            "Timings are short hosted-runner experiments and should be repeated before deployment decisions.",
            "This registry is a workflow artifact snapshot, not a permanent hardware inventory."
        ]
    }
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(registry, handle, indent=2)
    print(json.dumps(registry, indent=2))


if __name__ == "__main__":
    main()

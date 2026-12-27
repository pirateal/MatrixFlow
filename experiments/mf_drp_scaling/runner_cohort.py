#!/usr/bin/env python3
"""MatrixFlow homogeneous GitHub-hosted runner cohort selector.

A VM is fingerprinted and, in the acquisition stage, either rejected or used
immediately for its assigned INT4 row shard. Hosted VMs are ephemeral; a scout
VM is never assumed to be the same machine as a later acquisition VM.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import platform
import re
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def read_cpuinfo() -> list[dict[str, str]]:
    text = Path("/proc/cpuinfo").read_text(errors="replace")
    records: list[dict[str, str]] = []
    for block in re.split(r"\n\s*\n", text.strip()):
        record: dict[str, str] = {}
        for line in block.splitlines():
            if ":" in line:
                key, value = line.split(":", 1)
                record[key.strip()] = value.strip()
        if "processor" in record:
            records.append(record)
    return records


def size_bytes(value: str) -> int:
    match = re.fullmatch(r"\s*(\d+)\s*([KMG])(?:i?B)?\s*", value, re.I)
    if not match:
        return 0
    factor = {"K": 1024, "M": 1024 ** 2, "G": 1024 ** 3}[match.group(2).upper()]
    return int(match.group(1)) * factor


def read_caches() -> list[dict[str, Any]]:
    root = Path("/sys/devices/system/cpu")
    unique: dict[tuple[Any, ...], dict[str, Any]] = {}
    for index in root.glob("cpu[0-9]*/cache/index*"):
        try:
            level = int((index / "level").read_text().strip())
            cache_type = (index / "type").read_text().strip()
            raw_size = (index / "size").read_text().strip()
            shared = (index / "shared_cpu_list").read_text().strip()
            line_size = int((index / "coherency_line_size").read_text().strip())
            ways_path = index / "ways_of_associativity"
            ways = int(ways_path.read_text().strip()) if ways_path.exists() else 0
        except (OSError, ValueError):
            continue
        record = {
            "level": level,
            "type": cache_type,
            "size_bytes": size_bytes(raw_size),
            "shared_cpu_list": shared,
            "line_bytes": line_size,
            "ways": ways,
        }
        key = tuple(record[k] for k in (
            "level", "type", "size_bytes", "shared_cpu_list", "line_bytes", "ways"
        ))
        unique[key] = record
    return sorted(
        unique.values(),
        key=lambda c: (c["level"], c["type"], c["shared_cpu_list"], c["size_bytes"])
    )


def machine_signature() -> tuple[dict[str, Any], dict[str, Any]]:
    records = read_cpuinfo()
    if not records:
        raise RuntimeError("could not read processor records from /proc/cpuinfo")
    first = records[0]
    flags = set(first.get("flags", first.get("Features", "")).split())
    core_ids = {
        (r.get("physical id", "0"), r.get("core id", r.get("processor", "?")))
        for r in records
    }
    socket_ids = {r.get("physical id", "0") for r in records}
    caches = read_caches()
    signature = {
        "architecture": platform.machine(),
        "vendor_id": first.get("vendor_id", first.get("CPU implementer", "")),
        "cpu_family": first.get("cpu family", ""),
        "model": first.get("model", ""),
        "stepping": first.get("stepping", ""),
        "model_name": first.get("model name", first.get("Processor", "unknown")),
        "logical_cpus": len(records),
        "visible_physical_cores": len(core_ids),
        "visible_sockets": len(socket_ids),
        "avx2": "avx2" in flags,
        "caches": caches,
    }
    l3_bytes = sum(c["size_bytes"] for c in caches if c["level"] == 3)
    l2_bytes = sum(c["size_bytes"] for c in caches if c["level"] == 2)
    microcodes = sorted({r.get("microcode", "") for r in records if r.get("microcode")})
    metrics = {
        "cpu_model": signature["model_name"],
        "l3_bytes_total_vm_visible": l3_bytes,
        "l2_bytes_total_vm_visible": l2_bytes,
        "microcode_versions": microcodes,
        "avx512f_visible": "avx512f" in flags,
        "avx512_vnni_visible": "avx512_vnni" in flags,
        "avx_vnni_visible": "avx_vnni" in flags,
        "flags": sorted(flags),
    }
    return signature, metrics


def benchmark_metrics(path: str | None) -> tuple[float | None, float | None, str | None]:
    if not path:
        return None, None, "benchmark_not_supplied"
    data = Path(path).read_text(errors="replace")
    match = re.search(
        r"GEMM,dim=512,K=512,kernel=fused_packed_avx2,median_ms=([0-9.eE+-]+).*?GOPS=([0-9.eE+-]+)",
        data,
    )
    if not match:
        return None, None, "fused_packed_avx2_result_missing"
    try:
        return float(match.group(2)), float(match.group(1)), None
    except ValueError:
        return None, None, "benchmark_result_unparseable"


def fingerprint(signature: dict[str, Any]) -> str:
    canonical = json.dumps(signature, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def write_profile(args: argparse.Namespace) -> int:
    signature, metrics = machine_signature()
    gops, baseline_ms, bench_error = benchmark_metrics(args.benchmark)
    fp = fingerprint(signature)
    target_fp = None
    accepted = bool(signature["avx2"] and gops is not None)
    reason = "scout_candidate" if args.phase == "scout" else "target_not_checked"
    if args.phase == "acquire":
        raw_target = os.environ.get("TARGET_PROFILE_JSON", "")
        if not raw_target:
            raise RuntimeError("TARGET_PROFILE_JSON environment variable is missing")
        target = json.loads(raw_target)
        target_fp = target["fingerprint"]
        accepted = bool(signature["avx2"] and gops is not None and fp == target_fp)
        reason = "exact_fingerprint_match" if accepted else "fingerprint_or_avx2_mismatch"
    elif not signature["avx2"]:
        reason = "runtime_cpu_has_no_avx2"
    elif gops is None:
        reason = bench_error or "no_valid_int4_measurement"

    profile = {
        "candidate_id": args.candidate,
        "shard": args.candidate % 4,
        "phase": args.phase,
        "runner_label": args.runner,
        "captured_utc": datetime.now(timezone.utc).isoformat(),
        "fingerprint": fp,
        "signature": signature,
        "metrics": metrics,
        "int4_fused_avx2_gops": gops,
        "full_matrix_baseline_ms": baseline_ms,
        "accepted": accepted if args.phase == "acquire" else False,
        "scout_eligible": bool(signature["avx2"] and gops is not None),
        "target_fingerprint": target_fp,
        "decision": reason,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(profile, indent=2, sort_keys=True) + "\n")
    print(
        f"MF_DRP_COHORT_PROBE candidate={args.candidate} phase={args.phase} "
        f"cpu={metrics['cpu_model']!r} l3_bytes={metrics['l3_bytes_total_vm_visible']} "
        f"avx2={signature['avx2']} int4_gops={gops} fingerprint={fp} "
        f"accepted={str(accepted).lower()} decision={reason}"
    )
    return 0


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def select_target(args: argparse.Namespace) -> int:
    inbox = Path(args.inbox)
    groups: dict[str, list[dict[str, Any]]] = {}
    for path in sorted(inbox.glob("mf-drp-cohort-scout-*/profile.json")):
        try:
            p = load_json(path)
        except (OSError, json.JSONDecodeError):
            continue
        if p.get("scout_eligible") and p.get("int4_fused_avx2_gops") is not None:
            groups.setdefault(p["fingerprint"], []).append(p)

    eligible = []
    for fp, candidates in groups.items():
        if len(candidates) < args.min_count:
            continue
        l3 = candidates[0]["metrics"]["l3_bytes_total_vm_visible"]
        l2 = candidates[0]["metrics"]["l2_bytes_total_vm_visible"]
        gops = statistics.median(p["int4_fused_avx2_gops"] for p in candidates)
        eligible.append((l3, gops, len(candidates), l2, fp, candidates))
    if not eligible:
        print(
            f"No exact CPU/cache fingerprint appeared at least {args.min_count} times "
            f"in the scout batch. Increase the scout batch or repeat discovery.",
            file=sys.stderr,
        )
        for fp, candidates in groups.items():
            print(f"observed={len(candidates)} fingerprint={fp}", file=sys.stderr)
        return 2

    # Prefer maximum VM-visible L3, then median fused INT4 throughput, then
    # cohort frequency. This compares guest-visible cache and does not reserve it.
    eligible.sort(key=lambda x: (x[0], x[1], x[2], x[3]), reverse=True)
    l3, gops, count, l2, fp, candidates = eligible[0]
    exemplar = candidates[0]
    target = {
        "fingerprint": fp,
        "signature": exemplar["signature"],
        "l3_bytes_total_vm_visible": l3,
        "l2_bytes_total_vm_visible": l2,
        "scout_observations": count,
        "scout_candidate_ids": sorted(p["candidate_id"] for p in candidates),
        "median_int4_fused_avx2_gops": gops,
        "selection_rule": "highest VM-visible L3; then median fused INT4 AVX2 GOPS; then frequency",
    }
    Path(args.out).write_text(json.dumps(target, indent=2, sort_keys=True) + "\n")
    print(
        f"MF_DRP_COHORT_TARGET fingerprint={fp} observations={count} "
        f"l3_bytes={l3} median_int4_gops={gops:.6f} "
        f"candidate_ids={target['scout_candidate_ids']}"
    )
    for row in eligible:
        print(
            f"SCOUT_GROUP count={row[2]} l3_bytes={row[0]} median_gops={row[1]:.6f} "
            f"fingerprint={row[4]}"
        )
    return 0


def parse_worker_packet(path: Path) -> dict[str, Any]:
    lines = path.read_text().splitlines()
    if len(lines) < 3 or lines[0].strip() != "MFDRP_GEMM_SHARD 1":
        raise ValueError("bad shard packet header")
    fields = lines[1].split()
    if len(fields) != 12:
        raise ValueError("bad shard packet metadata")
    shard, count, m, n, k, first, rows, passes, elapsed, start, finish = map(int, fields[:11])
    baseline = float(fields[11])
    if passes <= 0 or elapsed <= 0 or finish <= start:
        raise ValueError("invalid shard timing metadata")
    return {
        "shard": shard, "count": count, "m": m, "n": n, "k": k,
        "first": first, "rows": rows, "passes": passes, "elapsed_ns": elapsed,
        "start_ns": start, "finish_ns": finish, "baseline_ms": baseline,
        "kernel_ms_per_pass": elapsed / 1_000_000.0 / passes,
    }


def select_acquisition(args: argparse.Namespace) -> int:
    inbox = Path(args.inbox)
    target = load_json(Path(args.target))
    target_fp = target["fingerprint"]
    by_shard: dict[int, list[dict[str, Any]]] = {0: [], 1: [], 2: [], 3: []}
    profiles_seen = 0
    accepted_seen = 0

    for profile_path in sorted(inbox.glob("mf-drp-cohort-acquire-*/profile.json")):
        profiles_seen += 1
        try:
            profile = load_json(profile_path)
            if not profile.get("accepted") or profile.get("fingerprint") != target_fp:
                continue
            accepted_seen += 1
            candidate = int(profile["candidate_id"])
            shard = candidate % 4
            packet_path = profile_path.parent / f"worker-{shard}.txt"
            if not packet_path.exists():
                continue
            metrics = parse_worker_packet(packet_path)
            if (
                metrics["shard"] != shard
                or metrics["count"] != 4
                or (metrics["m"], metrics["n"], metrics["k"]) != (512, 512, 512)
                or metrics["first"] != 128 * shard
                or metrics["rows"] != 128
            ):
                continue
            by_shard[shard].append({
                "candidate_id": candidate,
                "profile": profile,
                "packet_path": packet_path,
                "metrics": metrics,
            })
        except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
            continue

    print(
        f"ACQUISITION profiles={profiles_seen} exact_matches={accepted_seen} "
        + " ".join(f"shard{n}={len(by_shard[n])}" for n in range(4))
    )
    if any(not by_shard[n] for n in range(4)):
        print("No exact-matching candidate produced a shard for every slot.", file=sys.stderr)
        return 3

    best = None
    for combo in itertools.product(*(by_shard[n] for n in range(4))):
        latest_start = max(x["metrics"]["start_ns"] for x in combo)
        earliest_finish = min(x["metrics"]["finish_ns"] for x in combo)
        overlap = earliest_finish - latest_start
        if overlap <= 0:
            continue
        slowest = max(x["metrics"]["kernel_ms_per_pass"] for x in combo)
        total = sum(x["metrics"]["kernel_ms_per_pass"] for x in combo)
        score = (overlap, -slowest, -total)
        if best is None or score > best[0]:
            best = (score, combo)

    if best is None:
        print(
            "Matching workers did not provide one common execution interval. "
            "The coordinator will not combine non-overlapping candidates.",
            file=sys.stderr,
        )
        return 4

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report = Path(args.report)
    report.parent.mkdir(parents=True, exist_ok=True)
    score, combo = best
    selection = {
        "target_fingerprint": target_fp,
        "target_signature": target["signature"],
        "target_l3_bytes_total_vm_visible": target["l3_bytes_total_vm_visible"],
        "selected_workers": [],
        "common_overlap_ns": score[0],
    }
    lines = [
        "# Homogeneous runner cohort selection",
        "",
        f"- Target fingerprint: {target_fp}",
        f"- VM-visible L3: {target['l3_bytes_total_vm_visible']} bytes",
        f"- Scout observations: {target['scout_observations']}",
        f"- Candidate profiles found: {profiles_seen}",
        f"- Exact-matching candidates with shard packets: {accepted_seen}",
        f"- Four-worker common overlap: {score[0] / 1e9:.6f} seconds",
        "",
        "| Shard | Candidate | CPU | L3 (VM-visible) | INT4 baseline | Shard ms/pass |",
        "|---:|---:|---|---:|---:|---:|",
    ]
    for shard, item in enumerate(combo):
        destination = out_dir / f"worker-{shard}.txt"
        destination.write_bytes(item["packet_path"].read_bytes())
        p = item["profile"]
        m = item["metrics"]
        worker = {
            "shard": shard,
            "candidate_id": item["candidate_id"],
            "runner_label": p["runner_label"],
            "cpu_model": p["metrics"]["cpu_model"],
            "fingerprint": p["fingerprint"],
            "l3_bytes_total_vm_visible": p["metrics"]["l3_bytes_total_vm_visible"],
            "int4_fused_avx2_gops": p["int4_fused_avx2_gops"],
            "baseline_ms": m["baseline_ms"],
            "shard_ms_per_pass": m["kernel_ms_per_pass"],
            "start_ns": m["start_ns"],
            "finish_ns": m["finish_ns"],
        }
        selection["selected_workers"].append(worker)
        lines.append(
            f"| {shard} | {item['candidate_id']} | {worker['cpu_model']} | "
            f"{worker['l3_bytes_total_vm_visible']} | {worker['int4_fused_avx2_gops']:.3f} GOPS | "
            f"{worker['shard_ms_per_pass']:.6f} |"
        )
    (out_dir / "selected_workers.json").write_text(
        json.dumps(selection, indent=2, sort_keys=True) + "\n"
    )
    lines.extend([
        "",
        "The four selected packets share the exact CPU/cache fingerprint and a positive wall-clock overlap. "
        "Where multiple matching candidates existed for a shard slot, the selection maximised common overlap "
        "and then preferred the lower slowest-shard time.",
        "",
        "Rejected jobs exit after fingerprint comparison; GitHub disposes of their hosted VMs when their jobs end. "
        "The accepted worker VMs are also ephemeral and are not reusable by later workflow jobs.",
    ])
    report.write_text("\n".join(lines) + "\n")
    print(f"MF_DRP_COHORT_SELECTION=PASS overlap_ns={score[0]} fingerprint={target_fp}")
    for item in selection["selected_workers"]:
        print(
            f"SELECTED shard={item['shard']} candidate={item['candidate_id']} "
            f"cpu={item['cpu_model']} shard_ms_per_pass={item['shard_ms_per_pass']:.9f}"
        )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)

    p_profile = sub.add_parser("profile")
    p_profile.add_argument("--phase", choices=("scout", "acquire"), required=True)
    p_profile.add_argument("--candidate", type=int, required=True)
    p_profile.add_argument("--runner", default="unknown")
    p_profile.add_argument("--benchmark")
    p_profile.add_argument("--out", required=True)
    p_profile.set_defaults(func=write_profile)

    p_target = sub.add_parser("select-target")
    p_target.add_argument("--inbox", required=True)
    p_target.add_argument("--min-count", type=int, default=2)
    p_target.add_argument("--out", required=True)
    p_target.set_defaults(func=select_target)

    p_acquire = sub.add_parser("select-acquisition")
    p_acquire.add_argument("--inbox", required=True)
    p_acquire.add_argument("--target", required=True)
    p_acquire.add_argument("--out-dir", required=True)
    p_acquire.add_argument("--report", required=True)
    p_acquire.set_defaults(func=select_acquisition)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"runner cohort error: {exc}", file=sys.stderr)
        raise SystemExit(10)

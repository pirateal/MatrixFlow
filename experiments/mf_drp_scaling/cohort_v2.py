#!/usr/bin/env python3
"""Select a homogeneous set of MatrixFlow v2 binary GEMM shard packets."""
from __future__ import annotations
import argparse
import itertools
import json
import shutil
import struct
import sys
from pathlib import Path
from typing import Any

HEADER = struct.Struct("<8s6I4QdQ")
MAGIC = b"MFDRPI42"

def read_packet(path: Path) -> dict[str, Any]:
    raw = path.read_bytes()
    if len(raw) < HEADER.size:
        raise ValueError("packet shorter than v2 header")
    (magic, version, dim, shard, shards, first, rows,
     passes, elapsed_ns, start_ns, finish_ns, baseline_ms,
     checksum) = HEADER.unpack_from(raw)
    expected_size = HEADER.size + rows * dim * 4
    if magic != MAGIC or version != 2:
        raise ValueError("packet magic/version mismatch")
    if len(raw) != expected_size:
        raise ValueError(f"packet payload size mismatch: {len(raw)} != {expected_size}")
    if passes <= 0 or elapsed_ns <= 0 or finish_ns <= start_ns or baseline_ms <= 0:
        raise ValueError("invalid packet timing/baseline")
    if shards < 2 or shard >= shards or rows * shards != dim or first != shard * rows:
        raise ValueError("invalid row partition metadata")
    return {
        "dim": dim, "shard": shard, "shards": shards, "first": first,
        "rows": rows, "passes": passes, "elapsed_ns": elapsed_ns,
        "start_ns": start_ns, "finish_ns": finish_ns,
        "baseline_ms": baseline_ms, "checksum": checksum,
        "kernel_ms_per_pass": elapsed_ns / 1_000_000.0 / passes,
        "packet_bytes": len(raw),
    }

def select(args: argparse.Namespace) -> int:
    inbox = Path(args.inbox)
    target = json.loads(Path(args.target).read_text())
    target_fp = target["fingerprint"]
    by_shard: dict[int, list[dict[str, Any]]] = {s: [] for s in range(args.shards)}
    profiles_seen = accepted_seen = packet_seen = 0

    for profile_path in sorted(inbox.glob("mf-drp-4096-acquire-*/profile.json")):
        profiles_seen += 1
        try:
            profile = json.loads(profile_path.read_text())
            if not profile.get("accepted") or profile.get("fingerprint") != target_fp:
                continue
            accepted_seen += 1
            candidate = int(profile["candidate_id"])
            shard = candidate % args.shards
            packet_path = profile_path.parent / f"worker-{shard}.bin"
            if not packet_path.exists():
                continue
            packet = read_packet(packet_path)
            if (packet["dim"] != args.dim or packet["shards"] != args.shards
                    or packet["shard"] != shard
                    or packet["first"] != args.dim * shard // args.shards
                    or packet["rows"] != args.dim // args.shards):
                continue
            packet_seen += 1
            by_shard[shard].append({
                "candidate_id": candidate, "profile": profile,
                "packet_path": packet_path, "packet": packet,
            })
        except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
            print(f"SKIP {profile_path}: {exc}", file=sys.stderr)

    print(
        f"MF_DRP_V2_ACQUISITION profiles={profiles_seen} exact_matches={accepted_seen} "
        f"packets={packet_seen} " +
        " ".join(f"shard{s}={len(by_shard[s])}" for s in range(args.shards))
    )
    if any(not by_shard[s] for s in range(args.shards)):
        print("No valid exact-match worker packet for every shard.", file=sys.stderr)
        return 3

    best = None
    for combo in itertools.product(*(by_shard[s] for s in range(args.shards))):
        latest_start = max(x["packet"]["start_ns"] for x in combo)
        earliest_finish = min(x["packet"]["finish_ns"] for x in combo)
        overlap = earliest_finish - latest_start
        if overlap <= 0:
            continue
        slowest = max(x["packet"]["kernel_ms_per_pass"] for x in combo)
        aggregate = sum(x["packet"]["kernel_ms_per_pass"] for x in combo)
        score = (overlap, -slowest, -aggregate)
        if best is None or score > best[0]:
            best = (score, combo)
    if best is None:
        print("No four-worker common execution interval was found.", file=sys.stderr)
        return 4

    score, combo = best
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    selection = {
        "target_fingerprint": target_fp,
        "target_name": target.get("target_name"),
        "signature": target["signature"],
        "l3_bytes_total_vm_visible": target["l3_bytes_total_vm_visible"],
        "dimension": args.dim, "shards": args.shards,
        "common_overlap_ns": score[0], "selected_workers": [],
    }
    lines = [
        "# MatrixFlow v2 homogeneous INT4 cohort",
        "",
        f"- Target: {target.get('target_name', target_fp)}",
        f"- Exact fingerprint: {target_fp}",
        f"- VM-visible L3 per worker: {target['l3_bytes_total_vm_visible']} bytes",
        f"- Profiles examined: {profiles_seen}",
        f"- Exact fingerprint matches: {accepted_seen}",
        f"- Valid binary packets: {packet_seen}",
        f"- Common worker execution overlap: {score[0] / 1e9:.6f} seconds",
        "",
        "| Shard | Candidate | CPU | L3 visible | Baseline ms | Shard ms/pass | Packet MiB |",
        "|---:|---:|---|---:|---:|---:|---:|",
    ]
    for shard, item in enumerate(combo):
        shutil.copyfile(item["packet_path"], out_dir / f"worker-{shard}.bin")
        p = item["profile"]
        m = item["packet"]
        worker = {
            "shard": shard, "candidate_id": item["candidate_id"],
            "runner_label": p.get("runner_label"),
            "cpu_model": p.get("metrics", {}).get("cpu_model"),
            "fingerprint": p["fingerprint"],
            "l3_bytes_total_vm_visible": p.get("metrics", {}).get("l3_bytes_total_vm_visible"),
            "int4_fused_avx2_gops": p.get("int4_fused_avx2_gops"),
            **m,
        }
        selection["selected_workers"].append(worker)
        lines.append(
            f"| {shard} | {item['candidate_id']} | {worker['cpu_model']} | "
            f"{worker['l3_bytes_total_vm_visible']} | {m['baseline_ms']:.6f} | "
            f"{m['kernel_ms_per_pass']:.6f} | {m['packet_bytes']/1048576:.2f} |"
        )
    (out_dir / "selection.json").write_text(json.dumps(selection, indent=2) + "\n")
    lines.extend([
        "",
        "Selection maximises common overlap, then minimises the slowest shard time.",
        "The binary payload stores checked INT32 values; workers compute and validate using INT64 accumulators.",
        "The coordinator verifies the reassembled matrix against the full INT64 scalar reference.",
        "CPU/cache values are guest-visible; separate GitHub-hosted VMs do not form one coherent cache.",
    ])
    report = Path(args.report)
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text("\n".join(lines) + "\n")
    print(f"MF_DRP_V2_COHORT_SELECTION=PASS overlap_ns={score[0]} fingerprint={target_fp}")
    for worker in selection["selected_workers"]:
        print(
            f"MF_DRP_V2_SELECTED shard={worker['shard']} candidate={worker['candidate_id']} "
            f"shard_ms={worker['kernel_ms_per_pass']:.9f}"
        )
    return 0

def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("select")
    p.add_argument("--inbox", required=True)
    p.add_argument("--target", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--report", required=True)
    p.add_argument("--dim", type=int, default=4096)
    p.add_argument("--shards", type=int, default=4)
    p.set_defaults(func=select)
    args = parser.parse_args()
    return args.func(args)

if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"cohort v2 error: {exc}", file=sys.stderr)
        raise SystemExit(10)

#!/usr/bin/env python3
"""Rank same-runner inventory comments and choose two machines for Petals."""
from __future__ import annotations
import base64, json, sys
from pathlib import Path

run_id = sys.argv[1]
comments_path = Path(sys.argv[2])
comments = json.loads(comments_path.read_text(encoding="utf-8"))
marker = f"MFCPOOL_{run_id}_CANDIDATE "
candidates = {}
for item in comments:
    body = item.get("body", "")
    if marker not in body:
        continue
    tail = body.split(marker, 1)[1]
    try:
        fields = dict(part.split("=", 1) for part in tail.split() if "=" in part)
        candidate_id = fields["id"]
        report = json.loads(base64.b64decode(fields["report"]))
        if report.get("candidate") != candidate_id:
            continue
        mem = report.get("memory", {}).get("meminfo_bytes", {})
        available = int(mem.get("MemAvailable", 0))
        l3 = int(report.get("cache_summary", {}).get("l3_unified_largest_instance_bytes", 0))
        probe = report.get("network", {}).get("tcp_connect_probes", {}).get("bootstrap1.petals.dev:31337", {})
        bootstrap_ms = float(probe.get("median_ms", 1e9))
        download = report.get("bounded_probes", {}).get("download_5mb", "")
        try:
            download_bps = float(next(x.split("=", 1)[1] for x in download.split() if x.startswith("bytes_per_sec=")))
        except Exception:
            download_bps = 0.0
        if available < 8 * 1024**3 or l3 <= 0:
            continue
        candidates[candidate_id] = {
            "id": candidate_id,
            "architecture": report.get("cpu", {}).get("architecture"),
            "cpu": report.get("cpu", {}).get("model"),
            "l3_bytes": l3,
            "ram_available_bytes": available,
            "bootstrap_connect_ms": bootstrap_ms,
            "download_bytes_per_sec": download_bps,
        }
    except Exception as exc:
        print(f"skip malformed inventory comment: {type(exc).__name__}: {exc}", file=sys.stderr)

if len(candidates) < 2:
    raise SystemExit(f"Need at least two valid candidates; found {len(candidates)}")

ranked = sorted(
    candidates.values(),
    key=lambda x: (
        -x["l3_bytes"],
        -x["ram_available_bytes"],
        x["bootstrap_connect_ms"],
        -x["download_bytes_per_sec"],
    ),
)
selected = {
    "policy": "largest-visible-L3-first; RAM, bootstrap-connect latency, download rate as tie-breakers",
    "primary": ranked[0],
    "secondary": ranked[1],
    "ranked_candidates": ranked,
}
print(json.dumps(selected, indent=2))

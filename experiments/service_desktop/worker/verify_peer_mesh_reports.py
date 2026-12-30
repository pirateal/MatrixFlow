#!/usr/bin/env python3
"""Validate collected MatrixFlow host reports form a complete directed peer mesh.

Run this on an operator workstation after collecting one preflight JSON report from
each independent worker. Reports contain host/network measurements, never credentials.
"""
import argparse
import json
import re
import sys
from pathlib import Path


def analyze_reports(report_paths):
    if len(report_paths) < 2:
        raise ValueError("at least two independent worker reports are required")

    reports = {}
    for report_path in report_paths:
        path = Path(report_path).expanduser()
        data = json.loads(path.read_text(encoding="utf-8"))
        worker_id = data.get("worker_id")
        if not isinstance(worker_id, str) or not worker_id:
            raise ValueError(str(path) + ": report has no worker_id")
        if worker_id in reports:
            raise ValueError("duplicate source worker report: " + worker_id)

        host = data.get("host") or {}
        if host.get("host_supported") is not True:
            raise ValueError(worker_id + ": host is not a supported Ubuntu x86-64/ARM64 host")
        if host.get("architecture") not in ("x86_64", "aarch64"):
            raise ValueError(worker_id + ": unsupported reported architecture")

        routes = data.get("peer_routes")
        if routes is None and data.get("peer_route"):
            routes = [data["peer_route"]]
        if not isinstance(routes, list):
            raise ValueError(worker_id + ": peer_routes must be a list")
        reports[worker_id] = {"host": host, "routes": routes, "path": str(path)}

    worker_ids = set(reports)
    edges = {}
    route_summary = []
    payload_signatures = set()
    for source_id, record in reports.items():
        for route in record["routes"]:
            target_id = route.get("target_worker_id")
            if not isinstance(target_id, str) or not target_id:
                raise ValueError(source_id + ": route has no target_worker_id")
            if target_id == source_id:
                raise ValueError(source_id + ": self-route is not a valid mesh edge")
            if target_id not in worker_ids:
                raise ValueError(source_id + ": route target report missing: " + target_id)
            if route.get("service") != "matrixflow_echo":
                raise ValueError(source_id + " -> " + target_id + ": unexpected service")
            count = route.get("bytes_verified")
            seed = route.get("peer_seed", 1)
            digest = route.get("sha256")
            if type(count) is not int or count < 1:
                raise ValueError(source_id + " -> " + target_id + ": invalid verified byte count")
            if type(seed) is not int or not 0 <= seed <= 0xFFFFFFFF:
                raise ValueError(source_id + " -> " + target_id + ": invalid peer seed")
            if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
                raise ValueError(source_id + " -> " + target_id + ": invalid SHA-256 digest")
            edge = (source_id, target_id)
            if edge in edges:
                raise ValueError(source_id + " -> " + target_id + ": duplicate route entry")
            edges[edge] = route
            payload_signatures.add((count, seed, digest))
            route_summary.append({
                "source_worker_id": source_id,
                "target_worker_id": target_id,
                "bytes_verified": count,
                "sha256": digest,
                "elapsed_seconds": route.get("elapsed_seconds"),
                "mib_per_second": route.get("mib_per_second"),
            })

    expected_edges = {
        (source, target)
        for source in worker_ids
        for target in worker_ids
        if source != target
    }
    missing = sorted(expected_edges - set(edges))
    unexpected = sorted(set(edges) - expected_edges)
    if missing or unexpected:
        raise ValueError(json.dumps({
            "missing_directed_routes": [list(edge) for edge in missing],
            "unexpected_directed_routes": [list(edge) for edge in unexpected],
        }, sort_keys=True))
    if len(payload_signatures) != 1:
        raise ValueError("route reports used inconsistent byte count, seed or payload digest")

    architectures = {
        worker_id: record["host"]["architecture"]
        for worker_id, record in reports.items()
    }
    return {
        "schema_version": 1,
        "status": "PASS",
        "worker_count": len(worker_ids),
        "directed_route_count": len(edges),
        "bidirectional_pairs": len(edges) // 2,
        "architectures": architectures,
        "payload_bytes": next(iter(payload_signatures))[0],
        "payload_sha256": next(iter(payload_signatures))[2],
        "routes": sorted(route_summary, key=lambda item: (
            item["source_worker_id"], item["target_worker_id"]
        )),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", nargs="+", help="One preflight JSON report per worker")
    parser.add_argument("--output", default=None, help="Optional summary JSON output path")
    args = parser.parse_args()
    try:
        result = analyze_reports(args.reports)
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        print("MATRIXFLOW_PEER_MESH_FAIL " + str(exc), file=sys.stderr)
        return 1
    encoded = json.dumps(result, indent=2, sort_keys=True)
    if args.output:
        destination = Path(args.output).expanduser()
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(encoded + "\n", encoding="utf-8")
    print("MATRIXFLOW_PEER_MESH_PASS " + json.dumps({
        "worker_count": result["worker_count"],
        "directed_route_count": result["directed_route_count"],
        "bidirectional_pairs": result["bidirectional_pairs"],
        "architectures": result["architectures"],
        "payload_bytes": result["payload_bytes"],
        "payload_sha256": result["payload_sha256"],
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

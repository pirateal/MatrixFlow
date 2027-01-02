#!/usr/bin/env python3
"""Ephemeral four-guest KVM MapReduce pipeline over the live USGS earthquake feed.

The host provisions four Ubuntu KVM guests. One guest coordinates three workers.
Workers analyse disjoint event shards over a private TCP LAN. The coordinator
reduces the partials, verifies them against a complete local reference pass, and
writes JSON/CSV/HTML evidence before all guests are powered off.
"""
from __future__ import annotations

import argparse
import collections
import csv
import datetime as dt
import hashlib
import html
import json
import math
import os
import socket
import socketserver
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

PORT = 9340
MAX_TOP_PER_WORKER = 10
GLOBAL_TOP = 20


def canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def normalise_features(source):
    accepted = []
    skipped = 0
    for index, feature in enumerate(source.get("features", [])):
        try:
            props = feature.get("properties") or {}
            coords = (feature.get("geometry") or {}).get("coordinates")
            if not isinstance(coords, list) or len(coords) < 3:
                raise ValueError("missing coordinates")
            mag = float(props["mag"])
            lon, lat, depth_km = (float(coords[0]), float(coords[1]), float(coords[2]))
            time_ms = int(props["time"])
            if not all(math.isfinite(x) for x in (mag, lon, lat, depth_km)):
                raise ValueError("non-finite data")
            if not (-180 <= lon <= 180 and -90 <= lat <= 90):
                raise ValueError("invalid geographic coordinate")
            accepted.append({
                "source_index": index,
                "id": str(feature.get("id") or f"event-{index}"),
                "time_ms": time_ms,
                "mag_milli": int(round(mag * 1000)),
                "depth_m": int(round(depth_km * 1000)),
                "lat_e6": int(round(lat * 1_000_000)),
                "lon_e6": int(round(lon * 1_000_000)),
                "place": str(props.get("place") or "Unknown location"),
                "url": str(props.get("url") or ""),
                "tsunami": int(props.get("tsunami") or 0),
                "felt": int(props.get("felt") or 0),
                "status": str(props.get("status") or "unknown"),
            })
        except (KeyError, TypeError, ValueError, OverflowError):
            skipped += 1
    return accepted, skipped


def depth_bucket(depth_m):
    if depth_m is None:
        return "unknown"
    if depth_m < 10_000:
        return "<10 km"
    if depth_m < 50_000:
        return "10–50 km"
    if depth_m < 100_000:
        return "50–100 km"
    if depth_m < 300_000:
        return "100–300 km"
    return "300+ km"


def grid_key(event):
    lat_bin = max(0, min(17, (event["lat_e6"] + 90_000_000) // 10_000_000))
    lon_bin = max(0, min(35, (event["lon_e6"] + 180_000_000) // 10_000_000))
    return f"{lat_bin:02d}:{lon_bin:02d}"


def public_event(event):
    return {k: event[k] for k in (
        "id", "time_ms", "mag_milli", "depth_m", "lat_e6", "lon_e6",
        "place", "url", "tsunami", "felt", "status"
    )}


def event_order(event):
    return (event["mag_milli"], event["time_ms"], event["id"])


def compute_summary(events, top_n=MAX_TOP_PER_WORKER):
    mag_hist = collections.Counter()
    depth_hist = collections.Counter()
    grid_hist = collections.Counter()
    day_hist = collections.Counter()
    status_hist = collections.Counter()
    mag_sum = tsunami = felt_sum = 0
    top = []
    for event in events:
        mag = event["mag_milli"]
        mag_hist[str(mag // 1000)] += 1
        depth_hist[depth_bucket(event["depth_m"])] += 1
        grid_hist[grid_key(event)] += 1
        day_hist[str(event["time_ms"] // 86_400_000)] += 1
        status_hist[event["status"]] += 1
        mag_sum += mag
        tsunami += int(bool(event["tsunami"]))
        felt_sum += event["felt"]
        top.append(public_event(event))
    top.sort(key=event_order, reverse=True)
    return {
        "event_count": len(events),
        "magnitude_histogram": dict(sorted(mag_hist.items(), key=lambda x: int(x[0]))),
        "depth_histogram": dict(sorted(depth_hist.items())),
        "grid_histogram": dict(sorted(grid_hist.items())),
        "utc_day_histogram": dict(sorted(day_hist.items(), key=lambda x: int(x[0]))),
        "status_histogram": dict(sorted(status_hist.items())),
        "magnitude_sum_milli": mag_sum,
        "tsunami_event_count": tsunami,
        "felt_report_count": felt_sum,
        "top_events": top[:top_n],
    }


def merge_summaries(parts):
    def merge_counter(field, numeric=False):
        merged = collections.Counter()
        for part in parts:
            merged.update(part[field])
        return dict(sorted(merged.items(), key=lambda x: int(x[0]) if numeric else x[0]))

    all_top = []
    for part in parts:
        all_top.extend(part["top_events"])
    all_top.sort(key=event_order, reverse=True)
    return {
        "event_count": sum(p["event_count"] for p in parts),
        "magnitude_histogram": merge_counter("magnitude_histogram", True),
        "depth_histogram": merge_counter("depth_histogram"),
        "grid_histogram": merge_counter("grid_histogram"),
        "utc_day_histogram": merge_counter("utc_day_histogram", True),
        "status_histogram": merge_counter("status_histogram"),
        "magnitude_sum_milli": sum(p["magnitude_sum_milli"] for p in parts),
        "tsunami_event_count": sum(p["tsunami_event_count"] for p in parts),
        "felt_report_count": sum(p["felt_report_count"] for p in parts),
        "top_events": all_top[:GLOBAL_TOP],
    }


class WorkerHandler(socketserver.StreamRequestHandler):
    def handle(self):
        raw = self.rfile.readline()
        try:
            request = json.loads(raw)
            if request.get("protocol") != 1 or request.get("operation") != "analyse":
                raise ValueError("unsupported protocol or operation")
            if request.get("worker_id") != self.server.worker_id:
                raise ValueError("worker identity mismatch")
            events = request["events"]
            started = time.perf_counter()
            summary = compute_summary(events)
            elapsed = time.perf_counter() - started
            response = {
                "ok": True,
                "job_id": request["job_id"],
                "worker_id": self.server.worker_id,
                "shard_index": request["shard_index"],
                "event_count": len(events),
                "input_sha256": sha256_bytes(canonical(events)),
                "result_sha256": sha256_bytes(canonical(summary)),
                "compute_seconds": round(elapsed, 6),
                "summary": summary,
            }
            self.wfile.write(canonical(response) + b"\n")
        except Exception as exc:
            self.wfile.write(canonical({"ok": False, "error": str(exc)[:500]}) + b"\n")


class WorkerServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, address, worker_id):
        self.worker_id = worker_id
        super().__init__(address, WorkerHandler)


def run_worker(args):
    server = WorkerServer((args.listen, PORT), args.worker_id)
    print(json.dumps({
        "event": "MATRIXFLOW_EARTHQUAKE_WORKER_READY",
        "worker_id": args.worker_id,
        "listen": f"{args.listen}:{PORT}",
        "python": os.sys.version.split()[0],
    }), flush=True)
    server.serve_forever()


def call_worker(host, worker_id, shard_index, events, job_id):
    request = {
        "protocol": 1,
        "operation": "analyse",
        "job_id": job_id,
        "worker_id": worker_id,
        "shard_index": shard_index,
        "events": events,
    }
    expected_input = sha256_bytes(canonical(events))
    payload = canonical(request) + b"\n"
    with socket.create_connection((host, PORT), timeout=45) as sock:
        sock.settimeout(180)
        sock.sendall(payload)
        response_file = sock.makefile("rb")
        response = json.loads(response_file.readline())
    if not response.get("ok"):
        raise RuntimeError(f"{worker_id} returned error: {response.get('error')}")
    if response.get("worker_id") != worker_id or response.get("job_id") != job_id:
        raise RuntimeError(f"{worker_id} returned the wrong task identity")
    if response.get("input_sha256") != expected_input:
        raise RuntimeError(f"{worker_id} input digest mismatch")
    if response.get("event_count") != len(events):
        raise RuntimeError(f"{worker_id} event count mismatch")
    if response.get("result_sha256") != sha256_bytes(canonical(response["summary"])):
        raise RuntimeError(f"{worker_id} result digest mismatch")
    return response


def fmt_time(ms):
    return dt.datetime.fromtimestamp(ms / 1000, tz=dt.timezone.utc).isoformat().replace("+00:00", "Z")


def write_outputs(out_dir, source, source_hash, events, skipped, worker_rows, aggregate, reference_match):
    out_dir.mkdir(parents=True, exist_ok=True)
    metadata = source.get("metadata") or {}
    mean_mag = (aggregate["magnitude_sum_milli"] / aggregate["event_count"] / 1000
                if aggregate["event_count"] else None)
    top = aggregate["top_events"]
    summary = {
        "task": "MatrixFlow KVM distributed earthquake-feed analytics",
        "source": "USGS real-time GeoJSON — past 30 days, all earthquakes",
        "source_url": "https://earthquake.usgs.gov/earthquakes/feed/v1.0/summary/all_month.geojson",
        "retrieved_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "feed_metadata": {
            "title": metadata.get("title"),
            "generated_epoch_ms": metadata.get("generated"),
            "feed_feature_count": metadata.get("count", len(source.get("features", []))),
        },
        "input": {
            "source_file": "usgs-all-month.geojson",
            "source_sha256": source_hash,
            "source_feature_count": len(source.get("features", [])),
            "accepted_event_count": len(events),
            "skipped_feature_count": skipped,
        },
        "cluster": {
            "guest_count": 4,
            "coordinator_guest": "10.204.0.10",
            "worker_guests": ["10.204.0.11", "10.204.0.12", "10.204.0.13"],
            "guest_os": "Ubuntu Server 24.04",
            "guest_acceleration": "QEMU full-system KVM",
            "guest_allocation": "1 vCPU and 1024 MiB RAM per guest",
            "network": "private Linux bridge / QEMU TAP, 10.204.0.0/24",
            "transport": "bidirectional TCP request/response",
        },
        "workers": worker_rows,
        "aggregate": {
            **aggregate,
            "mean_magnitude": round(mean_mag, 4) if mean_mag is not None else None,
            "largest_event": top[0] if top else None,
            "top_events": top,
        },
        "validation": {
            "all_three_workers_replied": len(worker_rows) == 3,
            "worker_input_and_output_digests_verified": all(x["digests_verified"] for x in worker_rows),
            "event_partition_exactly_once": sum(x["event_count"] for x in worker_rows) == len(events),
            "distributed_reduce_matches_full_reference": reference_match,
            "passed": (
                len(worker_rows) == 3
                and all(x["digests_verified"] for x in worker_rows)
                and sum(x["event_count"] for x in worker_rows) == len(events)
                and reference_match
            ),
        },
        "interpretation": "This validates a real-data distributed ETL job across four KVM guests on one physical hosted runner. It is not a four-physical-server performance claim.",
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    with (out_dir / "top-events.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["rank", "magnitude", "time_utc", "place", "depth_km", "latitude", "longitude", "tsunami", "felt_reports", "event_id", "url"])
        for rank, event in enumerate(top, 1):
            writer.writerow([
                rank, event["mag_milli"] / 1000, fmt_time(event["time_ms"]), event["place"],
                event["depth_m"] / 1000, event["lat_e6"] / 1_000_000,
                event["lon_e6"] / 1_000_000, event["tsunami"], event["felt"],
                event["id"], event["url"],
            ])

    with (out_dir / "grid-hotspots.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["grid_cell_10deg", "event_count", "cell_center_latitude", "cell_center_longitude"])
        for key, count in sorted(aggregate["grid_histogram"].items(), key=lambda x: (-x[1], x[0])):
            lat_bin, lon_bin = (int(x) for x in key.split(":"))
            writer.writerow([key, count, lat_bin * 10 - 85, lon_bin * 10 - 175])

    with (out_dir / "magnitude-histogram.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["magnitude_floor", "event_count"])
        for bucket, count in aggregate["magnitude_histogram"].items():
            writer.writerow([bucket, count])

    rows = []
    for event in top[:10]:
        rows.append(
            "<tr><td>{}</td><td>{:.1f}</td><td>{}</td><td>{}</td></tr>".format(
                html.escape(fmt_time(event["time_ms"])),
                event["mag_milli"] / 1000,
                html.escape(event["place"]),
                html.escape(event["id"]),
            )
        )
    grid_rows = []
    for key, count in sorted(aggregate["grid_histogram"].items(), key=lambda x: (-x[1], x[0]))[:15]:
        grid_rows.append(f"<tr><td>{html.escape(key)}</td><td>{count}</td></tr>")
    report_html = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>MatrixFlow KVM Earthquake ETL</title>
<style>body{font:16px system-ui;margin:2rem auto;max-width:1100px;padding:0 1rem;color:#18212b}
h1,h2{color:#123b5d} .stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px}
.stats div{border:1px solid #ccd5dd;border-radius:10px;padding:14px}
table{border-collapse:collapse;width:100%;margin:1rem 0}th,td{border-bottom:1px solid #ddd;text-align:left;padding:8px}
small{color:#5b6670} code{overflow-wrap:anywhere}</style>
<h1>MatrixFlow KVM earthquake ETL</h1>
<p>USGS past-30-day GeoJSON processed by a four-guest KVM cluster: one coordinator and three worker VMs.</p>
<div class="stats">
<div><small>Processed events</small><h2>EVENTS</h2></div>
<div><small>Mean magnitude</small><h2>MEAN</h2></div>
<div><small>Largest magnitude</small><h2>LARGEST</h2></div>
<div><small>Tsunami-flagged events</small><h2>TSUNAMI</h2></div>
</div>
<h2>Validation</h2><p>All worker input/output digests verified; disjoint event shards reduced to the same result as a full reference pass.</p>
<h2>Largest recorded events in this feed</h2><table><tr><th>UTC</th><th>Magnitude</th><th>Place</th><th>Event ID</th></tr>TOP_ROWS</table>
<h2>Most active 10-degree grid cells</h2><table><tr><th>Grid cell</th><th>Events</th></tr>GRID_ROWS</table>
<p><small>Source: USGS GeoJSON feed. Retrieved UTC: RETRIEVED. Source SHA-256: <code>SOURCE_HASH</code>.</small></p>
</html>"""
    largest = top[0]["mag_milli"] / 1000 if top else 0
    report_html = (report_html.replace("EVENTS", str(aggregate["event_count"]))
                   .replace("MEAN", f"{mean_mag:.3f}" if mean_mag is not None else "n/a")
                   .replace("LARGEST", f"{largest:.1f}")
                   .replace("TSUNAMI", str(aggregate["tsunami_event_count"]))
                   .replace("TOP_ROWS", "".join(rows))
                   .replace("GRID_ROWS", "".join(grid_rows))
                   .replace("RETRIEVED", html.escape(summary["retrieved_at_utc"]))
                   .replace("SOURCE_HASH", source_hash))
    (out_dir / "report.html").write_text(report_html, encoding="utf-8")

    files = {}
    for name in ("summary.json", "top-events.csv", "grid-hotspots.csv", "magnitude-histogram.csv", "report.html"):
        files[name] = sha256_bytes((out_dir / name).read_bytes())
    manifest = {
        "source_sha256": source_hash,
        "accepted_events": len(events),
        "output_files": files,
        "validation_passed": summary["validation"]["passed"],
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary


def run_controller(args):
    source_path = Path(args.input)
    source_bytes = source_path.read_bytes()
    source_hash = sha256_bytes(source_bytes)
    source = json.loads(source_bytes)
    events, skipped = normalise_features(source)
    workers = [x.strip() for x in args.workers.split(",") if x.strip()]
    worker_ids = [f"worker-{i + 1}" for i in range(len(workers))]
    if len(workers) != 3:
        raise SystemExit("expected exactly three KVM worker addresses")
    shards = [events[i::3] for i in range(3)]
    job_id = f"usgs-{source_hash[:12]}"
    started = time.perf_counter()
    results = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        future_map = {
            pool.submit(call_worker, host, worker_ids[i], i, shards[i], job_id): i
            for i, host in enumerate(workers)
        }
        for future in as_completed(future_map):
            results.append(future.result())
    results.sort(key=lambda x: x["shard_index"])
    elapsed = time.perf_counter() - started

    worker_rows = []
    for result in results:
        expected = compute_summary(shards[result["shard_index"]])
        digest_ok = (
            result["input_sha256"] == sha256_bytes(canonical(shards[result["shard_index"]]))
            and result["result_sha256"] == sha256_bytes(canonical(expected))
            and result["summary"] == expected
        )
        worker_rows.append({
            "worker_id": result["worker_id"],
            "guest_address": workers[result["shard_index"]],
            "event_count": result["event_count"],
            "compute_seconds": result["compute_seconds"],
            "input_sha256": result["input_sha256"],
            "result_sha256": result["result_sha256"],
            "digests_verified": digest_ok,
        })

    reduced = merge_summaries([r["summary"] for r in results])
    full_reference = compute_summary(events, top_n=GLOBAL_TOP)
    reference_match = reduced == full_reference
    if not reference_match or not all(x["digests_verified"] for x in worker_rows):
        raise RuntimeError("distributed reduce failed exact reference validation")

    out_dir = Path(args.output)
    summary = write_outputs(out_dir, source, source_hash, events, skipped, worker_rows, reduced, reference_match)
    summary["job_elapsed_seconds"] = round(elapsed, 6)
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    manifest_path = out_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["output_files"]["summary.json"] = sha256_bytes(summary_path.read_bytes())
    manifest["job_elapsed_seconds"] = round(elapsed, 6)
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "event": "MATRIXFLOW_EARTHQUAKE_BATCH_PASS",
        "accepted_events": len(events),
        "skipped_features": skipped,
        "workers": worker_rows,
        "full_reference_match": reference_match,
        "elapsed_seconds": round(elapsed, 6),
        "report": str(summary_path),
        "passed": summary["validation"]["passed"],
    }, indent=2, sort_keys=True), flush=True)
    if not summary["validation"]["passed"]:
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="mode", required=True)
    worker = sub.add_parser("worker")
    worker.add_argument("--worker-id", required=True)
    worker.add_argument("--listen", default="0.0.0.0")
    controller = sub.add_parser("controller")
    controller.add_argument("--input", required=True)
    controller.add_argument("--workers", required=True)
    controller.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.mode == "worker":
        run_worker(args)
    else:
        run_controller(args)


if __name__ == "__main__":
    main()

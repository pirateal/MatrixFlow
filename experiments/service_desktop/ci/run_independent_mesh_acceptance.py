#!/usr/bin/env python3
"""Drive a real two-architecture MatrixFlow mesh over the temporary Pinggy TCP relay."""
import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx


def write_result(path, result):
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--admin-password", required=True)
    parser.add_argument("--worker-ids", nargs="+", required=True)
    parser.add_argument("--expected-architectures", nargs="+", required=True)
    parser.add_argument("--bytes", type=int, default=1_048_576)
    parser.add_argument("--seed", type=int, default=20261230)
    parser.add_argument("--worker-timeout", type=int, default=420)
    parser.add_argument("--mesh-timeout", type=int, default=420)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    if len(args.worker_ids) < 2 or len(args.worker_ids) != len(args.expected_architectures):
        parser.error("provide matching worker IDs and architecture labels for at least two workers")
    if len(args.worker_ids) != len(set(args.worker_ids)):
        parser.error("worker IDs must be unique")
    if not 1 <= args.bytes <= 1_048_576:
        parser.error("--bytes must be between 1 and 1048576")

    expected_arch = dict(zip(args.worker_ids, args.expected_architectures))
    result = {
        "schema_version": 1,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "status": "FAIL",
        "transport": "Pinggy TCP relay carrying MatrixFlow TLS 1.3 Mux",
        "worker_ids": args.worker_ids,
        "expected_architectures": expected_arch,
        "payload_bytes_per_directed_route": args.bytes,
        "seed": args.seed,
    }
    client = httpx.Client(base_url=args.base_url, timeout=15, trust_env=False)
    try:
        login = client.post("/api/v1/auth/login", json={"password": args.admin_password})
        if login.status_code != 200:
            raise RuntimeError("controller operator login failed: HTTP " + str(login.status_code))
        csrf = login.json().get("csrf_token")
        if not isinstance(csrf, str) or not csrf:
            raise RuntimeError("controller login did not return a CSRF token")
        headers = {"X-CSRF-Token": csrf}

        workers_by_id = {}
        deadline = time.monotonic() + args.worker_timeout
        while time.monotonic() < deadline:
            response = client.get("/api/v1/workers")
            if response.status_code != 200:
                raise RuntimeError("worker inventory returned HTTP " + str(response.status_code))
            inventory = response.json().get("workers", [])
            workers_by_id = {worker.get("worker_id"): worker for worker in inventory}
            ready = True
            for worker_id in args.worker_ids:
                worker = workers_by_id.get(worker_id)
                caps = (worker or {}).get("capabilities") or {}
                services = caps.get("peer_services") or []
                if not worker or worker.get("state") != "ONLINE" or not worker.get("mux_connected") or "matrixflow_echo" not in services:
                    ready = False
                    break
                if worker.get("architecture") != expected_arch[worker_id]:
                    raise RuntimeError(
                        worker_id + " reported architecture " + str(worker.get("architecture"))
                        + "; expected " + expected_arch[worker_id]
                    )
            if ready:
                break
            time.sleep(3)
        else:
            raise TimeoutError("not all expected workers became ONLINE with authenticated Mux sessions")

        result["workers"] = {
            worker_id: {
                "architecture": workers_by_id[worker_id].get("architecture"),
                "state": workers_by_id[worker_id].get("state"),
                "mux_connected": workers_by_id[worker_id].get("mux_connected"),
                "capabilities": workers_by_id[worker_id].get("capabilities"),
                "telemetry": workers_by_id[worker_id].get("telemetry"),
            }
            for worker_id in args.worker_ids
        }

        created = client.post(
            "/api/v1/jobs/network-mesh-probes",
            headers=headers,
            json={
                "worker_ids": args.worker_ids,
                "byte_count": args.bytes,
                "seed": args.seed,
            },
        )
        if created.status_code != 201:
            raise RuntimeError("controller rejected full mesh test: HTTP " + str(created.status_code) + " " + created.text[:300])
        mesh = created.json()
        mesh_id = mesh["mesh_run_id"]
        expected_edges = {
            (source, target)
            for source in args.worker_ids
            for target in args.worker_ids
            if source != target
        }
        queued_edges = {
            ((job.get("payload") or {}).get("source_worker_id"), (job.get("payload") or {}).get("target_worker_id"))
            for job in mesh.get("jobs", [])
        }
        if queued_edges != expected_edges:
            raise RuntimeError("controller did not queue the complete directed route set")
        result["mesh_run_id"] = mesh_id
        result["directed_route_count"] = len(expected_edges)

        mesh_deadline = time.monotonic() + args.mesh_timeout
        mesh_status = None
        while time.monotonic() < mesh_deadline:
            response = client.get("/api/v1/jobs/network-mesh-probes/" + mesh_id)
            if response.status_code != 200:
                raise RuntimeError("mesh status returned HTTP " + str(response.status_code))
            mesh_status = response.json()
            if mesh_status.get("complete"):
                break
            time.sleep(2)
        else:
            raise TimeoutError("not all directed mesh jobs completed before timeout")

        routes = mesh_status.get("routes", [])
        actual_edges = {
            (route.get("source_worker_id"), route.get("target_worker_id"))
            for route in routes
        }
        route_evidence = []
        for route in routes:
            data = route.get("result") or {}
            route_evidence.append({
                "source_worker_id": route.get("source_worker_id"),
                "target_worker_id": route.get("target_worker_id"),
                "status": route.get("status"),
                "bytes_verified": data.get("bytes_verified"),
                "sha256": data.get("sha256"),
                "elapsed_seconds": data.get("elapsed_seconds"),
                "mib_per_second": data.get("mib_per_second"),
                "error": route.get("error"),
            })
        all_success = (
            actual_edges == expected_edges
            and len(routes) == len(expected_edges)
            and all(route["status"] == "SUCCEEDED" for route in route_evidence)
            and all(route["bytes_verified"] == args.bytes for route in route_evidence)
            and all(isinstance(route["sha256"], str) and len(route["sha256"]) == 64 for route in route_evidence)
        )
        result["mesh_status"] = {
            "complete": mesh_status.get("complete"),
            "status_counts": mesh_status.get("status_counts"),
            "successful_routes": mesh_status.get("successful_routes"),
            "failed_routes": mesh_status.get("failed_routes"),
            "average_mib_per_second": mesh_status.get("average_mib_per_second"),
            "routes": route_evidence,
        }
        result["status"] = "PASS" if all_success else "FAIL"
        if not all_success:
            raise RuntimeError("full directed mesh did not pass every byte-count and SHA-256 check")
        return_code = 0
    except Exception as exc:
        result["error"] = type(exc).__name__ + ": " + str(exc)[:500]
        return_code = 1
    finally:
        result["finished_at"] = datetime.now(timezone.utc).isoformat()
        write_result(args.output, result)
        print("MATRIXFLOW_INDEPENDENT_HOST_MESH_" + result["status"])
        print(json.dumps({
            "status": result["status"],
            "worker_ids": result["worker_ids"],
            "directed_route_count": result.get("directed_route_count"),
            "mesh_run_id": result.get("mesh_run_id"),
            "error": result.get("error"),
        }, sort_keys=True))
        client.close()
    return return_code


if __name__ == "__main__":
    raise SystemExit(main())

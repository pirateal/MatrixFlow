"""Fail-closed reconciliation of controller and worker run evidence.

This module is offline: it reads JSON supplied by the caller and never opens
network connections or starts services. A worker job passing alone cannot
qualify a distributed pool when the controller failed.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path


def reconcile(report: dict) -> dict:
    if not isinstance(report, dict):
        raise TypeError("report must be an object")
    controller = report.get("controller")
    workers = report.get("workers")
    expected = report.get("expected_workers")
    if not isinstance(controller, dict) or not isinstance(workers, list):
        raise ValueError("controller object and workers array are required")
    if type(expected) is not int or expected < 1:
        raise ValueError("expected_workers must be a positive integer")

    ids = []
    valid_workers = []
    errors = []
    for index, worker in enumerate(workers):
        if not isinstance(worker, dict):
            errors.append(f"worker_{index}:invalid_record")
            continue
        wid = worker.get("worker_id")
        if not isinstance(wid, str) or not wid:
            errors.append(f"worker_{index}:missing_identity")
            continue
        ids.append(wid)
        if worker.get("status") != "success":
            errors.append(f"{wid}:job_not_successful")
        if worker.get("authenticated") is not True:
            errors.append(f"{wid}:not_authenticated")
        sent, received = worker.get("bytes_sent"), worker.get("bytes_received")
        if type(sent) is not int or type(received) is not int or sent <= 0 or received <= 0:
            errors.append(f"{wid}:bidirectional_payload_missing")
        digest = worker.get("sha256")
        if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest.lower()):
            errors.append(f"{wid}:invalid_payload_digest")
        valid_workers.append(wid)

    if len(ids) != len(set(ids)):
        errors.append("duplicate_worker_identity")
    if len(ids) != expected:
        errors.append("worker_count_mismatch")
    if controller.get("status") != "success":
        errors.append("controller_job_not_successful")
    if controller.get("rendezvous_published") is not True:
        errors.append("controller_rendezvous_not_published")
    if controller.get("pool_ready") is not True:
        errors.append("controller_pool_not_ready")

    qualified = not errors
    transports = {w.get("transport") for w in workers if isinstance(w, dict)}
    direct = qualified and transports == {"direct_tcp"}
    relay = qualified and transports == {"authenticated_relay"}
    return {
        "schema": "mfnf.run-evidence.v1",
        "qualified_pool": qualified,
        "worker_jobs_seen": len(workers),
        "unique_workers_seen": len(set(ids)),
        "expected_workers": expected,
        "transport_class": "direct_tcp" if direct else "authenticated_relay" if relay else "mixed_or_unqualified",
        "direct_connectivity": direct,
        "distributed_acceleration": False,
        "errors": sorted(set(errors)),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    result = reconcile(json.loads(args.report.read_text(encoding="utf-8")))
    print(json.dumps(result, sort_keys=True))
    return 0 if result["qualified_pool"] else 2


if __name__ == "__main__":
    raise SystemExit(main())

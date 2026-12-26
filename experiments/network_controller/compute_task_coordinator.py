#!/usr/bin/env python3
"""Seed, coordinate and verify an eight-worker MFC1 durable task experiment."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

from protocol import decode_frame, encode_frame

MAX_FRAME_BYTES = 262144


class CoordinatorError(RuntimeError):
    pass


def http_request(
    url: str,
    *,
    method: str = "GET",
    token: str | None = None,
    body: bytes | None = None,
    content_type: str | None = None,
    timeout: float = 30.0,
) -> tuple[int, bytes]:
    headers = {"Cache-Control": "no-store"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    if body is not None:
        headers["Content-Length"] = str(len(body))
        headers["Content-Type"] = content_type or "application/octet-stream"
    request = urllib.request.Request(url, data=body, headers=headers, method=method)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, response.read(MAX_FRAME_BYTES + 8192)
    except urllib.error.HTTPError as error:
        return error.code, error.read(8192)
    except (urllib.error.URLError, TimeoutError, OSError) as error:
        raise CoordinatorError(f"HTTP transport error for {url}: {error}") from error


def github_request(
    repository: str,
    issue_number: int,
    github_token: str,
    *,
    method: str = "GET",
    comment: str | None = None,
) -> Any:
    url = (
        f"https://api.github.com/repos/{repository}/issues/"
        f"{issue_number}/comments?per_page=100"
    )
    body = None if comment is None else json.dumps({"body": comment}).encode("utf-8")
    status, raw = http_request(
        url,
        method=method,
        token=github_token,
        body=body,
        content_type="application/json",
    )
    if not 200 <= status < 300:
        raise CoordinatorError(f"GitHub issue API returned HTTP {status}: {raw[:500]!r}")
    try:
        return json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise CoordinatorError("GitHub issue API returned invalid JSON") from error


def post_comment(
    repository: str,
    issue_number: int,
    github_token: str,
    body: str,
) -> None:
    github_request(
        repository,
        issue_number,
        github_token,
        method="POST",
        comment=body,
    )


def expected_payload(task_index: int, payload_bytes: int) -> bytes:
    return bytes(
        ((task_index * 31) + (offset * 17) + (offset >> 4)) & 0xFF
        for offset in range(payload_bytes)
    )


def wait_for_workers(
    repository: str,
    issue_number: int,
    github_token: str,
    run_id: str,
    worker_count: int,
    timeout_seconds: float,
) -> list[str]:
    required = [
        f"MFCQ_{run_id}_worker-{index}_READY"
        for index in range(worker_count)
    ]
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        comments = github_request(repository, issue_number, github_token)
        bodies = [str(item.get("body", "")) for item in comments]
        missing = [
            marker for marker in required
            if not any(marker in body for body in bodies)
        ]
        print(
            f"MFCQ_READY_BARRIER ready={worker_count-len(missing)}/{worker_count}",
            flush=True,
        )
        if not missing:
            return required
        time.sleep(2)
    raise CoordinatorError(
        "timed out waiting for all workers: " + ", ".join(
            marker for marker in required
            if not any(
                marker in str(item.get("body", ""))
                for item in github_request(repository, issue_number, github_token)
            )
        )
    )


def request_json(
    base_url: str,
    path: str,
    token: str,
    *,
    method: str = "GET",
    value: dict[str, Any] | None = None,
) -> tuple[int, Any]:
    body = None if value is None else json.dumps(value).encode("utf-8")
    status, raw = http_request(
        base_url + path,
        method=method,
        token=token,
        body=body,
        content_type="application/json",
    )
    if status == 204:
        return status, None
    try:
        result = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise CoordinatorError(
            f"invalid JSON response from {path}: HTTP {status}, {raw[:500]!r}"
        ) from error
    return status, result


def seed_tasks(
    base_url: str,
    admin_token: str,
    run_id: str,
    task_count: int,
    payload_bytes: int,
) -> list[dict[str, str]]:
    records = []
    for index in range(task_count):
        task_id = f"mfq-{run_id}-{index:04d}"
        payload = expected_payload(index, payload_bytes)
        payload_sha = hashlib.sha256(payload).hexdigest()
        frame = encode_frame(
            {
                "task_id": task_id,
                "queue_name": "cpu",
                "task_type": "matrixflow.sha256.v1",
                "max_attempts": 2,
            },
            payload,
            MAX_FRAME_BYTES,
        )
        status, raw = http_request(
            base_url + "/v1/tasks",
            method="POST",
            token=admin_token,
            body=frame,
            content_type="application/vnd.matrixflow.frame",
        )
        if status not in (200, 202):
            raise CoordinatorError(
                f"could not enqueue {task_id}: HTTP {status} {raw[:500]!r}"
            )
        acknowledgement = json.loads(raw.decode("utf-8"))
        if acknowledgement.get("payload_sha256") != payload_sha:
            raise CoordinatorError(f"queue acknowledged an incorrect hash for {task_id}")
        records.append({"task_id": task_id, "payload_sha256": payload_sha})
    print(
        f"MFCQ_SEED=PASS tasks={task_count} payload_bytes={payload_bytes} "
        f"total_input_bytes={task_count*payload_bytes}",
        flush=True,
    )
    return records


def verify_all_results(
    base_url: str,
    admin_token: str,
    records: list[dict[str, str]],
    worker_ids: list[str],
) -> dict[str, Any]:
    worker_counts: Counter[str] = Counter()
    verified_bytes = 0
    for index, record in enumerate(records):
        task_id = record["task_id"]
        quoted_id = urllib.parse.quote(task_id, safe="")
        status, state = request_json(
            base_url, f"/v1/tasks/{quoted_id}", admin_token
        )
        if status != 200 or not isinstance(state, dict) or state.get("ok") is not True:
            raise CoordinatorError(f"task status unavailable for {task_id}: {status} {state}")
        task = state["task"]
        if task.get("status") != "succeeded":
            raise CoordinatorError(f"task {task_id} ended in {task.get('status')}")
        if task.get("payload_sha256") != record["payload_sha256"]:
            raise CoordinatorError(f"stored input hash mismatch for {task_id}")
        worker_id = task.get("completed_by")
        if worker_id not in worker_ids:
            raise CoordinatorError(f"unknown completed_by identity for {task_id}: {worker_id!r}")
        worker_counts[worker_id] += 1

        status, raw = http_request(
            base_url + f"/v1/tasks/result/{quoted_id}",
            token=admin_token,
        )
        if status != 200:
            raise CoordinatorError(f"task result unavailable for {task_id}: HTTP {status}")
        metadata, result_payload = decode_frame(raw, MAX_FRAME_BYTES)
        expected = hashlib.sha256(expected_payload(index, len(result_payload) if False else 0)).digest()
        # The result is the 32-byte SHA-256 of the original task payload.
        expected_payload_hash = hashlib.sha256(
            expected_payload(index, args_payload_size := verify_all_results.payload_bytes)
        ).digest()
        if result_payload != expected_payload_hash:
            raise CoordinatorError(f"binary result mismatch for {task_id}")
        result_digest = hashlib.sha256(result_payload).hexdigest()
        if metadata.get("task_id") != task_id:
            raise CoordinatorError(f"result frame task ID mismatch for {task_id}")
        if metadata.get("result_sha256") != result_digest:
            raise CoordinatorError(f"result frame checksum metadata mismatch for {task_id}")
        if task.get("result_sha256") != result_digest:
            raise CoordinatorError(f"task status result hash mismatch for {task_id}")
        verified_bytes += len(result_payload)

    missing_workers = sorted(set(worker_ids) - set(worker_counts))
    if missing_workers:
        raise CoordinatorError(
            "not every GitHub worker received work: " + ", ".join(missing_workers)
        )
    return {
        "task_count": len(records),
        "verified_result_count": len(records),
        "verified_result_bytes": verified_bytes,
        "worker_counts": dict(sorted(worker_counts.items())),
        "workers_participated": len(worker_counts),
        "all_workers_participated": True,
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    admin_token = os.environ.get("MFC_ADMIN_TOKEN", "")
    github_token = os.environ.get("GH_TOKEN", "")
    if not admin_token or not github_token:
        raise CoordinatorError("MFC_ADMIN_TOKEN and GH_TOKEN are required")

    status, health = http_request(args.base_url + "/health")
    if status != 200 or json.loads(health.decode("utf-8")).get("ok") is not True:
        raise CoordinatorError("controller public health probe failed")

    records = seed_tasks(
        args.base_url, admin_token, args.run_id,
        args.task_count, args.payload_bytes,
    )
    queue_ready = (
        f"MFCQ_{args.run_id}_QUEUE_READY url={args.base_url} "
        f"tasks={args.task_count} payload_bytes={args.payload_bytes}"
    )
    post_comment(args.repository, args.issue_number, github_token, queue_ready)
    print("MFCQ_QUEUE_READY=PASS", flush=True)

    wait_for_workers(
        args.repository,
        args.issue_number,
        github_token,
        args.run_id,
        args.worker_count,
        args.ready_timeout,
    )
    post_comment(
        args.repository, args.issue_number, github_token,
        f"MFCQ_{args.run_id}_START",
    )
    print("MFCQ_START=PASS all_workers={}".format(args.worker_count), flush=True)

    worker_ids = [f"worker-{index}" for index in range(args.worker_count)]
    deadline = time.monotonic() + args.run_timeout
    last_report = 0.0
    while time.monotonic() < deadline:
        status, stats = request_json(
            args.base_url, "/v1/tasks/stats", admin_token
        )
        if status != 200:
            raise CoordinatorError(f"queue stats failed: HTTP {status} {stats}")
        if stats.get("failed", 0):
            raise CoordinatorError(f"one or more compute tasks failed: {stats}")
        if time.monotonic() - last_report >= 5:
            last_report = time.monotonic()
            print("MFCQ_QUEUE_STATS=" + json.dumps(stats, sort_keys=True), flush=True)
        if stats.get("succeeded") == args.task_count:
            break
        time.sleep(1)
    else:
        raise CoordinatorError("timed out waiting for all compute tasks to complete")

    # All tasks are now complete. Verify worker attribution and every binary result
    # before releasing the workers with the DONE rendezvous marker.
    verify_all_results.payload_bytes = args.payload_bytes
    summary = verify_all_results(
        args.base_url, admin_token, records, worker_ids
    )
    summary.update({
        "run_id": args.run_id,
        "controller_url": args.base_url,
        "payload_bytes_per_task": args.payload_bytes,
        "input_bytes": args.task_count * args.payload_bytes,
        "queue_stats": stats,
        "completed_at_unix": time.time(),
    })
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    post_comment(
        args.repository, args.issue_number, github_token,
        f"MFCQ_{args.run_id}_DONE",
    )
    print("MFCQ_DISTRIBUTED_RUN=PASS", flush=True)
    print("MFCQ_SUMMARY=" + json.dumps(summary, sort_keys=True), flush=True)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--repository", required=True)
    parser.add_argument("--issue-number", required=True, type=int)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--task-count", type=int, default=64)
    parser.add_argument("--payload-bytes", type=int, default=65536)
    parser.add_argument("--worker-count", type=int, default=8)
    parser.add_argument("--ready-timeout", type=float, default=240)
    parser.add_argument("--run-timeout", type=float, default=480)
    parser.add_argument("--output", default="matrixflow-durable-queue-summary.json")
    args = parser.parse_args()
    if not 1 <= args.task_count <= 2048:
        parser.error("task-count must be between 1 and 2048")
    if not 1 <= args.payload_bytes <= MAX_FRAME_BYTES:
        parser.error("payload-bytes exceeds the configured MFC frame limit")
    if args.worker_count < 1:
        parser.error("worker-count must be positive")
    args.base_url = args.base_url.rstrip("/")
    try:
        run(args)
    except Exception as error:
        github_token = os.environ.get("GH_TOKEN", "")
        if github_token:
            try:
                post_comment(
                    args.repository,
                    args.issue_number,
                    github_token,
                    f"MFCQ_{args.run_id}_ABORT reason={type(error).__name__}",
                )
            except Exception:
                pass
        print(
            f"MFCQ_CONTROLLER_ERROR type={type(error).__name__} message={error}",
            file=sys.stderr,
            flush=True,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

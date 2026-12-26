#!/usr/bin/env python3
"""GitHub-hosted MatrixFlow compute worker using the authenticated MFC1 task API.

The worker joins through an outbound HTTPS URL, authenticates with a
job-scoped GitHub OIDC token, claims fenced task leases, and returns binary
results over the existing MFC1 frame codec. It never accepts a worker ID from
the network: the controller derives identity from the OIDC audience.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

from protocol import decode_frame, encode_frame

RETRYABLE_HTTP = {429, 500, 502, 503, 504}
MAX_FRAME_BYTES = 262144
URL_PATTERN = re.compile(r"https://[A-Za-z0-9.-]+\.trycloudflare\.com")


class WorkerError(RuntimeError):
    pass


def http_request(
    url: str,
    *,
    method: str = "GET",
    token: str | None = None,
    body: bytes | None = None,
    content_type: str | None = None,
    timeout: float = 20.0,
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
        raise WorkerError(f"HTTP transport error for {url}: {error}") from error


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
        timeout=20,
    )
    if not 200 <= status < 300:
        raise WorkerError(f"GitHub issue API returned HTTP {status}: {raw[:500]!r}")
    try:
        return json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise WorkerError("GitHub issue API returned invalid JSON") from error


def has_marker(
    repository: str,
    issue_number: int,
    github_token: str,
    marker: str,
) -> bool:
    comments = github_request(repository, issue_number, github_token)
    return any(marker in str(item.get("body", "")) for item in comments)


def discover_controller(
    repository: str,
    issue_number: int,
    github_token: str,
    run_id: str,
    timeout_seconds: float,
) -> str:
    marker = f"MFCQ_{run_id}_QUEUE_READY"
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        comments = github_request(repository, issue_number, github_token)
        for item in reversed(comments):
            body = str(item.get("body", ""))
            if marker not in body:
                continue
            match = URL_PATTERN.search(body)
            if not match:
                continue
            url = match.group(0).rstrip("/")
            parsed = urllib.parse.urlsplit(url)
            if parsed.scheme != "https" or not parsed.hostname:
                continue
            status, raw = http_request(url + "/health", timeout=10)
            if status == 200:
                try:
                    if json.loads(raw.decode("utf-8")).get("ok") is True:
                        return url
                except (UnicodeDecodeError, json.JSONDecodeError):
                    pass
        time.sleep(2)
    raise WorkerError("timed out waiting for a healthy MatrixFlow controller URL")


def post_comment(
    repository: str,
    issue_number: int,
    github_token: str,
    message: str,
) -> None:
    github_request(
        repository,
        issue_number,
        github_token,
        method="POST",
        comment=message,
    )


def run_worker(args: argparse.Namespace) -> dict[str, Any]:
    token = os.environ.get("MFC_WORKER_TOKEN", "")
    github_token = os.environ.get("GH_TOKEN", "")
    if not token or not github_token:
        raise WorkerError("MFC_WORKER_TOKEN and GH_TOKEN are required")

    base_url = discover_controller(
        args.repository,
        args.issue_number,
        github_token,
        args.run_id,
        args.connect_timeout,
    )
    health_status, health_raw = http_request(base_url + "/health", timeout=10)
    if health_status != 200 or json.loads(health_raw.decode("utf-8")).get("ok") is not True:
        raise WorkerError(f"controller health check failed: HTTP {health_status}")

    ready_marker = f"MFCQ_{args.run_id}_{args.worker_id}_READY"
    post_comment(
        args.repository, args.issue_number, github_token,
        ready_marker,
    )
    print(f"MFCQ_WORKER_READY id={args.worker_id} url={base_url}", flush=True)

    start_marker = f"MFCQ_{args.run_id}_START"
    abort_marker = f"MFCQ_{args.run_id}_ABORT"
    done_marker = f"MFCQ_{args.run_id}_DONE"
    start_deadline = time.monotonic() + args.start_timeout
    while time.monotonic() < start_deadline:
        if has_marker(args.repository, args.issue_number, github_token, abort_marker):
            raise WorkerError("controller aborted the distributed task experiment")
        if has_marker(args.repository, args.issue_number, github_token, start_marker):
            break
        time.sleep(2)
    else:
        raise WorkerError("timed out waiting for the controller START marker")

    print(f"MFCQ_WORKER_START id={args.worker_id}", flush=True)
    claim_url = base_url + "/v1/tasks/claim"
    complete_url = base_url + "/v1/tasks/complete"
    claim_body = json.dumps(
        {"queue_name": args.queue_name, "lease_seconds": args.lease_seconds}
    ).encode("utf-8")
    started = time.monotonic()
    last_control_check = 0.0
    completed = 0
    total_input_bytes = 0
    total_result_bytes = 0
    deadline = started + args.max_runtime
    while time.monotonic() < deadline:
        status, raw = http_request(
            claim_url,
            method="POST",
            token=token,
            body=claim_body,
            content_type="application/json",
        )
        if status == 204:
            now = time.monotonic()
            if now - last_control_check >= 2.0:
                last_control_check = now
                if has_marker(args.repository, args.issue_number, github_token, abort_marker):
                    raise WorkerError("controller aborted the task queue")
                if has_marker(args.repository, args.issue_number, github_token, done_marker):
                    break
            time.sleep(0.5)
            continue
        if status in RETRYABLE_HTTP or status == 530:
            # The controller deliberately tears down its temporary public tunnel
            # after verifying all results. Check the GitHub rendezvous marker
            # before treating a late Cloudflare 530 as a worker failure.
            if has_marker(args.repository, args.issue_number, github_token, abort_marker):
                raise WorkerError("controller aborted the task queue")
            if has_marker(args.repository, args.issue_number, github_token, done_marker):
                print(
                    f"MFCQ_WORKER_DRAIN_COMPLETE id={args.worker_id} "
                    f"after_tunnel_status={status}",
                    flush=True,
                )
                break
            print(f"MFCQ_CLAIM_RETRY id={args.worker_id} status={status}", flush=True)
            time.sleep(1)
            continue
        if status != 200:
            raise WorkerError(f"task claim failed with HTTP {status}: {raw[:500]!r}")

        metadata, payload = decode_frame(raw, MAX_FRAME_BYTES)
        if hashlib.sha256(payload).hexdigest() != metadata.get("payload_sha256"):
            raise WorkerError(f"claimed task {metadata.get('task_id')} payload checksum mismatch")
        if metadata.get("queue_name") != args.queue_name:
            raise WorkerError("controller returned a task from the wrong queue")

        # This experiment performs a deterministic byte-tile transform:
        # SHA-256 over the entire binary tile. The digest is the result payload.
        result_payload = hashlib.sha256(payload).digest()
        completion = encode_frame(
            {
                "task_id": metadata["task_id"],
                "lease_token": metadata["lease_token"],
            },
            result_payload,
            MAX_FRAME_BYTES,
        )
        complete_status, complete_raw = http_request(
            complete_url,
            method="POST",
            token=token,
            body=completion,
            content_type="application/vnd.matrixflow.frame",
        )
        if complete_status != 200:
            raise WorkerError(
                f"task {metadata['task_id']} completion failed with HTTP "
                f"{complete_status}: {complete_raw[:500]!r}"
            )
        response = json.loads(complete_raw.decode("utf-8"))
        if response.get("completed") is not True or response.get("result_sha256") != hashlib.sha256(result_payload).hexdigest():
            raise WorkerError(f"task {metadata['task_id']} completion acknowledgement is invalid")
        completed += 1
        total_input_bytes += len(payload)
        total_result_bytes += len(result_payload)
        print(
            f"MFCQ_TASK_DONE worker={args.worker_id} task={metadata['task_id']} "
            f"attempt={metadata['attempts']} input_bytes={len(payload)} "
            f"input_sha256={metadata['payload_sha256']} "
            f"result_sha256={hashlib.sha256(result_payload).hexdigest()}",
            flush=True,
        )

    if time.monotonic() >= deadline:
        raise WorkerError(f"worker exceeded max runtime with {completed} tasks completed")

    summary = {
        "worker_id": args.worker_id,
        "completed_tasks": completed,
        "input_bytes": total_input_bytes,
        "result_bytes": total_result_bytes,
        "elapsed_seconds": round(time.monotonic() - started, 3),
    }
    print("MFCQ_WORKER_SUMMARY=" + json.dumps(summary, sort_keys=True), flush=True)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository", required=True)
    parser.add_argument("--issue-number", required=True, type=int)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--worker-id", required=True)
    parser.add_argument("--queue-name", default="cpu")
    parser.add_argument("--connect-timeout", type=float, default=240)
    parser.add_argument("--start-timeout", type=float, default=240)
    parser.add_argument("--max-runtime", type=float, default=480)
    parser.add_argument("--lease-seconds", type=float, default=120)
    args = parser.parse_args()
    try:
        run_worker(args)
    except Exception as error:
        print(
            f"MFCQ_WORKER_ERROR id={args.worker_id} "
            f"type={type(error).__name__} message={error}",
            file=sys.stderr,
            flush=True,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

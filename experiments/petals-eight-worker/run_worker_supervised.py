#!/usr/bin/env python3
"""Run a Petals worker until its matching GitHub Actions client job completes.

Workers use the workflow-scoped GITHUB_TOKEN with actions:read to watch the
client job. A hard runtime remains as a fail-safe if the API is unavailable.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request


API_ROOT = "https://api.github.com"


def latest_job_status(payload: dict, expected_name: str):
    """Return the latest attempt's status/conclusion for an exact job name."""
    matches = [
        job for job in payload.get("jobs", [])
        if job.get("name") == expected_name
    ]
    if not matches:
        return None
    matches.sort(
        key=lambda job: (
            int(job.get("run_attempt") or 0),
            job.get("started_at") or "",
            int(job.get("id") or 0),
        )
    )
    return matches[-1].get("status"), matches[-1].get("conclusion")


def fetch_client_job_status(token: str, repository: str, run_id: str, job_name: str):
    query = urllib.parse.urlencode({"per_page": 100})
    url = f"{API_ROOT}/repos/{repository}/actions/runs/{run_id}/jobs?{query}"
    request = urllib.request.Request(
        url,
        headers={
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {token}",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "MatrixFlow-Petals-Worker-Supervisor",
        },
    )
    with urllib.request.urlopen(request, timeout=15) as response:
        payload = json.loads(response.read().decode("utf-8"))
    return latest_job_status(payload, job_name)


def stop_process_group(process: subprocess.Popen, grace_seconds: float) -> int:
    if process.poll() is not None:
        return process.returncode
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return process.wait()
    try:
        return process.wait(timeout=grace_seconds)
    except subprocess.TimeoutExpired:
        print("MFC_WORKER_SUPERVISOR_FORCE_KILL=PASS", flush=True)
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        return process.wait()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--poll-interval", type=float, default=10.0)
    parser.add_argument("--max-runtime", type=float, default=570.0)
    parser.add_argument("--grace-seconds", type=float, default=12.0)
    parser.add_argument("--client-job-name", default=os.environ.get("MF_CLIENT_JOB_NAME", ""))
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()

    token = os.environ.get("GITHUB_TOKEN", "")
    repository = os.environ.get("GITHUB_REPOSITORY", "")
    run_id = os.environ.get("GITHUB_RUN_ID", "")
    if not (token and repository and run_id and args.client_job_name):
        print("MFC_WORKER_SUPERVISOR_CONFIG=FAIL missing GitHub job metadata/token", flush=True)
        return 2
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("a worker command is required after --")

    print(
        f"MFC_WORKER_SUPERVISOR=START run_id={run_id} "
        f"client_job={args.client_job_name!r} max_runtime={args.max_runtime}s",
        flush=True,
    )
    process = subprocess.Popen(command, start_new_session=True)
    deadline = time.monotonic() + args.max_runtime
    last_api_error = 0.0

    while process.poll() is None:
        if time.monotonic() >= deadline:
            print("MFC_WORKER_SUPERVISOR_STOP=MAX_RUNTIME", flush=True)
            return_code = stop_process_group(process, args.grace_seconds)
            return return_code if return_code != 0 else 124

        try:
            job = fetch_client_job_status(token, repository, run_id, args.client_job_name)
            if job and job[0] == "completed":
                print(
                    "MFC_WORKER_SUPERVISOR_STOP=CLIENT_JOB_COMPLETED "
                    f"conclusion={job[1]}",
                    flush=True,
                )
                stop_process_group(process, args.grace_seconds)
                return 0
            if job is None:
                print("MFC_WORKER_SUPERVISOR_CLIENT_JOB=NOT_VISIBLE_YET", flush=True)
        except (urllib.error.URLError, TimeoutError, ValueError, OSError) as exc:
            now = time.monotonic()
            if now - last_api_error >= 30:
                print(
                    f"MFC_WORKER_SUPERVISOR_API_RETRY={type(exc).__name__}: {exc}",
                    flush=True,
                )
                last_api_error = now

        time.sleep(max(1.0, args.poll_interval))

    code = process.returncode
    print(f"MFC_WORKER_SUPERVISOR_CHILD_EXIT={code}", flush=True)
    return code


if __name__ == "__main__":
    raise SystemExit(main())

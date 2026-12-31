#!/usr/bin/env python3
"""Live, read-only GitHub Actions cohort monitor for MatrixFlow worker workflows.

The monitor uses only the standard library and the workflow's GITHUB_TOKEN.
It observes job and step transitions; it does not cancel jobs or access worker
payloads. MatrixFlow worker telemetry will be layered on the existing pool
control stream separately.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _request_json(url: str, token: str, timeout: float = 10.0) -> dict[str, Any]:
    request = urllib.request.Request(
        url,
        headers={
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {token}",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "MatrixFlow-Runner-Monitor/1.0",
        },
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def _duration(started: str | None, completed: str | None) -> str:
    if not started:
        return "—"
    try:
        a = datetime.fromisoformat(started.replace("Z", "+00:00"))
        b = datetime.fromisoformat((completed or datetime.now(timezone.utc).isoformat()).replace("Z", "+00:00"))
        seconds = max(0, int((b - a).total_seconds()))
        return f"{seconds // 60:02d}:{seconds % 60:02d}"
    except (TypeError, ValueError):
        return "—"


def _targets(jobs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    selected = []
    for job in jobs:
        name = str(job.get("name", ""))
        if name == "Authenticated AI compute pool controller" or name.startswith("workers ("):
            selected.append(job)
    return sorted(selected, key=lambda j: str(j.get("name", "")))


def render(jobs: list[dict[str, Any]], expected: int) -> tuple[str, bool, bool]:
    targets = _targets(jobs)
    rows = []
    any_failed = False
    all_done = len(targets) >= expected
    for job in targets:
        status = job.get("status", "unknown")
        conclusion = job.get("conclusion") or ""
        steps = job.get("steps") or []
        active = next((s for s in reversed(steps) if s.get("status") == "in_progress"), None)
        failed_step = next((s for s in steps if s.get("conclusion") == "failure"), None)
        phase = active.get("name", "waiting") if active else (
            failed_step.get("name", "finished") if failed_step else
            (steps[-1].get("name", "queued") if steps else "queued")
        )
        if conclusion in {"failure", "cancelled", "timed_out", "action_required"}:
            any_failed = True
        if status != "completed":
            all_done = False
        rows.append(
            f"| {job.get('name','?')} | {status} | {conclusion or '—'} | "
            f"{phase} | {_duration(job.get('started_at'), job.get('completed_at'))} |"
        )
    header = [
        f"MatrixFlow cohort: {len(targets)}/{expected} jobs visible",
        "",
        "| Job | State | Result | Current/last step | Elapsed |",
        "|---|---|---|---|---:|",
        *rows,
    ]
    if any_failed:
        header.extend(["", "**Failure detected.** Inspect the failed job and step above; the monitor remains read-only."])
    elif all_done:
        header.extend(["", "**Cohort complete.** All expected controller/worker jobs have finished."])
    return "\n".join(header), any_failed, all_done


def _cancel_run(url: str, token: str) -> None:
    request = urllib.request.Request(
        url, data=b"", method="POST",
        headers={
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {token}",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "MatrixFlow-Runner-Monitor/1.0",
        },
    )
    with urllib.request.urlopen(request, timeout=10.0) as response:
        if response.status not in (202, 409):
            raise RuntimeError(f"unexpected cancel response: HTTP {response.status}")


def monitor(
    repo: str,
    run_id: int,
    token: str,
    *,
    api_url: str = "https://api.github.com",
    interval: float = 5.0,
    expected: int = 9,
    startup_timeout: float = 180.0,
    max_runtime: float = 1800.0,
    fetch=_request_json,
    sleep=time.sleep,
    emit=print,
    summary_path: str | None = None,
    cancel_on_failure: bool = False,
    cancel=_cancel_run,
) -> int:
    url = f"{api_url.rstrip('/')}/repos/{repo}/actions/runs/{run_id}/jobs?per_page=100"
    started = time.monotonic()
    visible_once = False
    previous = None
    while time.monotonic() - started <= max_runtime:
        payload = fetch(url, token)
        jobs = payload.get("jobs", [])
        report, failed, done = render(jobs, expected)
        if _targets(jobs):
            visible_once = True
        if report != previous:
            emit("\n" + report, flush=True)
            previous = report
        if summary_path:
            Path(summary_path).write_text(report + "\n", encoding="utf-8")
        if failed and cancel_on_failure:
            cancel(api_url.rstrip("/") + "/repos/" + repo + "/actions/runs/" + str(run_id) + "/cancel", token)
            emit("Requested workflow cancellation after cohort failure.", flush=True)
            return 1
        if done:
            return 1 if failed else 0
        if not visible_once and time.monotonic() - started > startup_timeout:
            emit("ERROR: no controller/worker jobs became visible before startup deadline", flush=True)
            return 2
        sleep(interval)
    emit(f"ERROR: monitor runtime limit reached ({max_runtime:.0f}s)", flush=True)
    return 2


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default=os.getenv("GITHUB_REPOSITORY"), required=False)
    parser.add_argument("--run-id", type=int, default=int(os.getenv("GITHUB_RUN_ID", "0")))
    parser.add_argument("--api-url", default="https://api.github.com")
    parser.add_argument("--interval", type=float, default=5.0)
    parser.add_argument("--expected-jobs", type=int, default=9)
    parser.add_argument("--startup-timeout", type=float, default=180.0)
    parser.add_argument("--max-runtime", type=float, default=1800.0)
    parser.add_argument("--cancel-on-failure", action="store_true",
                        help="cancel the whole workflow run immediately when a cohort job fails")
    parser.add_argument("--summary", default=os.getenv("GITHUB_STEP_SUMMARY"))
    args = parser.parse_args()
    token = os.getenv("GITHUB_TOKEN")
    if not args.repo or not args.run_id or not token:
        parser.error("GITHUB_REPOSITORY, GITHUB_RUN_ID and GITHUB_TOKEN are required")
    return monitor(
        args.repo, args.run_id, token, api_url=args.api_url,
        interval=args.interval, expected=args.expected_jobs,
        startup_timeout=args.startup_timeout, max_runtime=args.max_runtime,
        summary_path=args.summary, cancel_on_failure=args.cancel_on_failure,
    )


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""MatrixFlow 6975P-C cache acquisition coordinator.

Only exact Intel Xeon 6975P-C runners exposing exactly 480 MiB of VM-visible
L3 are accepted. Qualified workers publish a run-scoped artifact and remain
active while doing bounded 256 MiB cache-resident workload tests. They release
when the target artifact count is reached or the bounded acquisition timeout
expires.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import random
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone

TARGET_MODEL_TOKEN = "6975P-C"
TARGET_L3_MIB = 480
TARGET_L3_BYTES = TARGET_L3_MIB * 1024 * 1024
ARTIFACT_PREFIX = "cache-hunter-6975-"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def github_api(path: str) -> dict:
    base = os.environ.get("GH_API_URL", os.environ.get("GITHUB_API_URL", "https://api.github.com")).rstrip("/")
    repo = os.environ.get("GH_REPOSITORY", os.environ.get("GITHUB_REPOSITORY", ""))
    run_id = os.environ.get("GH_RUN_ID", os.environ.get("GITHUB_RUN_ID", ""))
    token = os.environ.get("GH_TOKEN", os.environ.get("GITHUB_TOKEN", ""))
    if not repo or not run_id or not token:
        raise RuntimeError("GH_REPOSITORY, GH_RUN_ID and GH_TOKEN/GITHUB_TOKEN are required")
    url = f"{base}/repos/{repo}/actions/runs/{run_id}/{path.lstrip('/')}"
    request = urllib.request.Request(
        url,
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "MatrixFlow-Cache-Hunter-6975",
        },
    )
    for attempt in range(5):
        try:
            with urllib.request.urlopen(request, timeout=20) as response:
                return json.load(response)
        except urllib.error.HTTPError as exc:
            if exc.code in (403, 429, 502, 503, 504) and attempt < 4:
                retry = exc.headers.get("Retry-After")
                delay = int(retry) if retry and retry.isdigit() else min(30, 2 ** (attempt + 1))
                print(f"GITHUB_API_RETRY status={exc.code} delay={delay}s", flush=True)
                time.sleep(delay)
                continue
            raise
        except (urllib.error.URLError, TimeoutError):
            if attempt >= 4:
                raise
            time.sleep(min(20, 2 ** (attempt + 1)))
    raise RuntimeError("GitHub API retries exhausted")


def qualified_artifacts() -> list[dict]:
    # Only qualifying reports are uploaded under this prefix, so one page is
    # sufficient for the 20-worker target. Paginate defensively if it grows.
    data = github_api("artifacts?per_page=100&page=1")
    return [
        artifact
        for artifact in data.get("artifacts", [])
        if artifact.get("name", "").startswith(ARTIFACT_PREFIX)
        and not artifact.get("expired", False)
    ]


def write_output(key: str, value: str) -> None:
    output = os.environ.get("GITHUB_OUTPUT")
    if output:
        with open(output, "a", encoding="utf-8") as stream:
            stream.write(f"{key}={value}\n")


def gate(args: argparse.Namespace) -> int:
    count = len(qualified_artifacts())
    proceed = count < args.target
    print(f"QUALIFIED_ARTIFACTS={count}/{args.target}")
    print(f"CONTINUE_PROBING={str(proceed).lower()}")
    write_output("continue", str(proceed).lower())
    return 0


def qualify(args: argparse.Namespace) -> int:
    path = pathlib.Path(args.report)
    report = json.loads(path.read_text(encoding="utf-8"))
    cpu_model = str(report.get("cpu_model", ""))
    l3_bytes = int(report.get("unique_visible_l3_bytes", 0))
    model_match = TARGET_MODEL_TOKEN in cpu_model.upper()
    cache_match = l3_bytes == TARGET_L3_BYTES
    accepted = model_match and cache_match
    report["acquisition_target"] = {
        "cpu_model_token": TARGET_MODEL_TOKEN,
        "required_l3_mib": TARGET_L3_MIB,
        "model_match": model_match,
        "cache_match": cache_match,
        "qualified": accepted,
        "qualified_utc": utc_now() if accepted else None,
    }
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"TARGET_QUALIFIED={str(accepted).lower()} "
        f"CPU={cpu_model!r} L3_MIB={l3_bytes / 1048576:.2f}"
    )
    write_output("target_qualified", str(accepted).lower())
    return 0


def cache_workload(seconds: float, working_set_mib: int) -> dict:
    """Exercise a bounded random-access working set sized below a 480 MiB L3."""
    size = max(16, working_set_mib) * 1024 * 1024
    buffer = bytearray(size)
    rng = random.Random(6975480)
    offsets = [rng.randrange(size) for _ in range(250_000)]
    deadline = time.perf_counter() + max(0.1, seconds)
    rounds = 0
    checksum = 0
    started = time.perf_counter()
    while time.perf_counter() < deadline:
        for offset in offsets:
            checksum ^= buffer[offset]
        rounds += 1
    elapsed = time.perf_counter() - started
    return {
        "working_set_mib": working_set_mib,
        "elapsed_seconds": round(elapsed, 3),
        "rounds": rounds,
        "touches": rounds * len(offsets),
        "checksum": checksum,
    }


def hold(args: argparse.Namespace) -> int:
    started = time.monotonic()
    deadline = started + args.max_wait_seconds
    checks = 0
    last_count = -1

    while time.monotonic() < deadline:
        count = len(qualified_artifacts())
        checks += 1
        if count != last_count:
            print(f"QUALIFIED_ARTIFACTS={count}/{args.target}", flush=True)
            last_count = count

        if count >= args.target:
            print("ACQUISITION_TARGET_REACHED=true", flush=True)
            benchmark_start = utc_now()
            metrics = cache_workload(args.final_benchmark_seconds, args.working_set_mib)
            benchmark_end = utc_now()
            result = {
                "target_count": args.target,
                "qualified_artifact_count": count,
                "wait_seconds": round(time.monotonic() - started, 3),
                "registry_checks": checks,
                "final_benchmark_started_utc": benchmark_start,
                "final_benchmark_finished_utc": benchmark_end,
                "final_benchmark": metrics,
            }
            pathlib.Path(args.result).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
            print("FINAL_CACHE_WORKLOAD=" + json.dumps(result, sort_keys=True), flush=True)
            return 0

        # Useful work while waiting: repeated random-access tests against a
        # 256 MiB working set, followed by a bounded poll interval.
        metrics = cache_workload(args.cycle_seconds, args.working_set_mib)
        print("CACHE_CYCLE=" + json.dumps(metrics, sort_keys=True), flush=True)
        remaining = deadline - time.monotonic()
        if remaining > 0:
            time.sleep(min(args.poll_seconds, remaining))

    print(
        f"ACQUISITION_TARGET_TIMEOUT target={args.target} "
        f"current={last_count} waited={args.max_wait_seconds}s",
        file=sys.stderr,
    )
    return 2


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="mode", required=True)

    p_gate = sub.add_parser("gate")
    p_gate.add_argument("--target", type=int, default=20)
    p_gate.set_defaults(func=gate)

    p_qualify = sub.add_parser("qualify")
    p_qualify.add_argument("--report", required=True)
    p_qualify.set_defaults(func=qualify)

    p_hold = sub.add_parser("hold")
    p_hold.add_argument("--target", type=int, default=20)
    p_hold.add_argument("--max-wait-seconds", type=int, default=900)
    p_hold.add_argument("--poll-seconds", type=int, default=15)
    p_hold.add_argument("--cycle-seconds", type=float, default=4.0)
    p_hold.add_argument("--final-benchmark-seconds", type=float, default=60.0)
    p_hold.add_argument("--working-set-mib", type=int, default=256)
    p_hold.add_argument("--result", default="acquisition-result.json")
    p_hold.set_defaults(func=hold)

    args = parser.parse_args()
    if getattr(args, "target", 20) < 1 or getattr(args, "target", 20) > 20:
        parser.error("target must be between 1 and 20 for this 20-slot acquisition cohort")
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())

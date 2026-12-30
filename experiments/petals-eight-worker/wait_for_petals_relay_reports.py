#!/usr/bin/env python3
"""Wait until all eight run-scoped Petals relay probe artifacts are published."""
from __future__ import annotations

import argparse
import glob
import json
import os
import time
import urllib.error
import urllib.request


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reports-dir", default="selected-workers")
    parser.add_argument("--timeout-seconds", type=int, default=360)
    args = parser.parse_args()

    token = os.environ["GH_TOKEN"]
    api = os.environ.get("GH_API_URL", "https://api.github.com").rstrip("/")
    repo = os.environ["GH_REPOSITORY"]
    run_id = os.environ["GH_RUN_ID"]
    reports = [json.load(open(p, encoding="utf-8")) for p in glob.glob(args.reports_dir + "/*.json")]
    reports.sort(key=lambda x: str(x["worker_id"]))
    reports = reports[:8]
    expected = {f"petals-relay-{str(x['worker_id'])}" for x in reports}
    if len(expected) != 8:
        raise SystemExit(f"expected eight selected cache reports, found {len(expected)}")

    url = f"{api}/repos/{repo}/actions/runs/{run_id}/artifacts?per_page=100"
    request = urllib.request.Request(url, headers={
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "MatrixFlow-Petals-Relay-Qualification",
    })
    deadline = time.monotonic() + args.timeout_seconds
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(request, timeout=20) as response:
                payload = json.loads(response.read().decode("utf-8"))
            available = {x["name"] for x in payload.get("artifacts", [])}
            found = expected & available
            print(f"MFC_RELAY_REPORT_ARTIFACTS={len(found)}/8", flush=True)
            if expected <= available:
                print("MFC_RELAY_REPORT_SET=COMPLETE", flush=True)
                return 0
        except (urllib.error.URLError, TimeoutError) as exc:
            print(f"MFC_RELAY_REPORT_POLL_ERROR={type(exc).__name__}", flush=True)
        time.sleep(5)
    missing = sorted(expected - available) if "available" in locals() else sorted(expected)
    raise SystemExit(f"timed out waiting for eight Petals relay reports; missing={missing}")


if __name__ == "__main__":
    raise SystemExit(main())

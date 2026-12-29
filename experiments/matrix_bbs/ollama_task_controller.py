#!/usr/bin/env python3
"""Seed and independently verify Ollama-driven Matrix BBS tasks."""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from bbs import api


TASKS = [
    ("AGENT-01", "model-driven sum_i64", {"operation": "sum_i64", "values": [17, 25, -4]},
     {"operation": "sum_i64", "count": 3, "sum": 38}),
    ("AGENT-02", "model-driven sha256", {"operation": "sha256", "data": "MatrixFlow Ollama task proof"}, None),
]


def seed(url: str, token: str) -> None:
    from task_worker import execute
    for agent, title, payload, _ in TASKS:
        task = api(url, token, "POST", "/api/v1/tasks", {
            "project": "ollama-model-agent-proof", "title": title,
            "payload": payload, "assigned_to": agent,
        })
        print("OLLAMA_TASK_SEEDED=" + json.dumps({
            "id": task["id"], "assigned_to": task["assigned_to"],
            "title": task["title"],
        }, sort_keys=True), flush=True)


def verify(url: str, token: str, wait_seconds: int = 0, poll_interval: float = 5.0) -> None:
    from task_worker import execute
    deadline = time.monotonic() + max(0, wait_seconds)
    by_agent = {}
    while True:
        tasks = api(url, token, "GET", "/api/v1/tasks", {"project": "ollama-model-agent-proof"})["tasks"]
        by_agent = {task["assigned_to"]: task for task in tasks}
        if set(by_agent) == {"AGENT-01", "AGENT-02"} and all(
            by_agent[name]["status"] == "submitted" for name in ("AGENT-01", "AGENT-02")
        ):
            break
        if time.monotonic() >= deadline:
            break
        print("OLLAMA_TASK_CONTROLLER_WAITING=" + json.dumps({
            "statuses": {name: by_agent[name]["status"] for name in by_agent},
            "seconds_remaining": max(0, int(deadline-time.monotonic())),
        }, sort_keys=True), flush=True)
        time.sleep(max(0.5, poll_interval))
    if set(by_agent) != {"AGENT-01", "AGENT-02"}:
        raise RuntimeError(f"EXPECTED_TWO_ASSIGNED_TASKS got={sorted(by_agent)}")
    for agent, _, payload, _ in TASKS:
        task = by_agent[agent]
        expected = {"ok": True, "worker": agent, "task_id": task["id"],
                    "output": execute(payload)}
        if task["status"] != "submitted" or task["result"] != expected:
            raise RuntimeError("OLLAMA_TASK_RESULT_MISMATCH " + json.dumps({
                "agent": agent, "status": task["status"], "result": task["result"],
                "expected": expected,
            }, sort_keys=True))
        checked = api(url, token, "POST", f"/api/v1/tasks/{task['id']}/verify", {"accepted": True})
        if checked["status"] != "completed":
            raise RuntimeError("CONTROLLER_VERIFICATION_FAILED")
        print("OLLAMA_MODEL_TASK_CONTROLLER_VERIFIED=" + json.dumps({
            "agent": agent, "task_id": task["id"], "status": checked["status"],
            "result": checked["result"],
        }, sort_keys=True), flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("seed", "verify"))
    parser.add_argument("--url", default=os.getenv("MATRIX_BBS_URL", "http://10.239.0.11:8787"))
    parser.add_argument("--token-file", required=True)
    parser.add_argument("--wait-seconds", type=int, default=0)
    parser.add_argument("--poll-interval", type=float, default=5.0)
    args = parser.parse_args()
    token = Path(args.token_file).read_text().strip()
    if not token:
        parser.error("token file is empty")
    if args.command == "seed":
        seed(args.url, token)
    else:
        verify(args.url, token, args.wait_seconds, args.poll_interval)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""End-to-end live qualification for MatrixFlow assistant + local Ollama.

Run against an already-running local assistant. Exercises task planning, follow-up
chat replies, static project generation, and the preview HTTP route. No GPU required.
"""
from __future__ import annotations

import json
import os
import sys
import time
import urllib.error
import urllib.request

BASE = os.environ.get("MATRIXFLOW_ASSISTANT_URL", "http://127.0.0.1:8080").rstrip("/")
TIMEOUT = int(os.environ.get("MATRIXFLOW_LIVE_TEST_TIMEOUT", "600"))


def request(path: str, method: str = "GET", body: dict | None = None):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(
        BASE + path, data=data, method=method,
        headers={"Content-Type": "application/json", "Accept": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=30) as response:
        raw = response.read(2 * 1024 * 1024)
        content_type = response.headers.get("Content-Type", "")
        if "application/json" in content_type:
            return response.status, json.loads(raw) if raw else {}
        return response.status, raw


def wait_for(label, fn, predicate, timeout=TIMEOUT):
    deadline = time.monotonic() + timeout
    last = None
    while time.monotonic() < deadline:
        last = fn()
        if predicate(last):
            print("PASS", label, flush=True)
            return last
        time.sleep(2)
    raise RuntimeError("%s timed out; last response: %s" % (label, str(last)[:1200]))


def main() -> int:
    _, health = request("/api/v1/health")
    assert health.get("ok") and health.get("public_access"), health
    print("PASS HTTP health", flush=True)

    _, created = request("/api/v1/tasks", "POST", {
        "prompt": "Create a concise two-step plan for testing a small CPU-only MatrixFlow chat service.",
        "allow_public_tools": False,
    })
    task_id = created["task"]["id"]
    print("TASK_ID", task_id, flush=True)

    task_data = wait_for(
        "model task planning + assistant's first reply",
        lambda: request("/api/v1/tasks/" + task_id)[1],
        lambda d: d["task"]["status"] in ("awaiting_approval", "failed")
        and any(m["role"] == "assistant" and m["status"] == "complete" for m in d["messages"]),
    )
    if task_data["task"]["status"] != "awaiting_approval":
        raise RuntimeError("planning failed: " + str(task_data["task"].get("error")))

    _, accepted = request("/api/v1/tasks/" + task_id + "/messages", "POST", {
        "content": "Reply with a short confirmation and explain why the plan is CPU-only."
    })
    user_message_id = accepted["message"]["id"]
    chat_data = wait_for(
        "follow-up chat request + model reply",
        lambda: request("/api/v1/tasks/" + task_id)[1],
        lambda d: any(m["role"] == "assistant" and m["id"] > user_message_id
                      and m["status"] == "complete" for m in d["messages"])
        or any(m["id"] == user_message_id and m["status"] == "failed" for m in d["messages"]),
    )
    failed = [m for m in chat_data["messages"] if m["id"] == user_message_id and m["status"] == "failed"]
    if failed:
        raise RuntimeError("follow-up chat failed; inspect execution events")

    _, build = request("/api/v1/tasks/" + task_id + "/build", "POST", {
        "prompt": "Build a tiny responsive status page with a heading saying MatrixFlow Live Test and a short CPU-only test status. Keep it simple."
    })
    assert build.get("status") == "building", build
    built = wait_for(
        "model project generation + workspace write",
        lambda: request("/api/v1/tasks/" + task_id)[1],
        lambda d: any(f["path"] == "index.html" for f in d.get("files", []))
        or any(e["event"] == "workspace.build_failed" for e in d.get("events", [])),
    )
    failures = [e for e in built.get("events", []) if e["event"] == "workspace.build_failed"]
    if failures:
        raise RuntimeError("project build failed: " + str(failures[-1].get("details")))

    _, preview = request("/preview/" + task_id + "/index.html")
    assert b"MatrixFlow Live Test" in preview, "preview did not contain generated marker"
    print("PASS generated project preview HTTP route", flush=True)
    print("MATRIXFLOW_LIVE_E2E_PASS", flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (Exception, AssertionError) as exc:
        print("MATRIXFLOW_LIVE_E2E_FAIL", type(exc).__name__, str(exc), file=sys.stderr, flush=True)
        raise

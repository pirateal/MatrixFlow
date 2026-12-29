"""Allowlisted Matrix BBS task worker; never executes shell commands or user code."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import secrets
import time

from bbs import api


def execute(payload: dict) -> dict:
    """Execute one bounded, deterministic operation from the built-in registry."""
    if not isinstance(payload, dict):
        raise ValueError("PAYLOAD_MUST_BE_OBJECT")
    operation = payload.get("operation")
    if operation == "sha256":
        value = payload.get("data")
        if not isinstance(value, str) or len(value.encode("utf-8")) > 24_000:
            raise ValueError("INVALID_SHA256_INPUT")
        raw = value.encode("utf-8")
        return {"operation": operation, "bytes": len(raw),
                "sha256": hashlib.sha256(raw).hexdigest()}
    if operation == "sum_i64":
        values = payload.get("values")
        if (not isinstance(values, list) or len(values) > 4096
                or any(isinstance(x, bool) or not isinstance(x, int)
                       or not -(2**63) <= x < 2**63 for x in values)):
            raise ValueError("INVALID_SUM_INPUT")
        total = sum(values)
        if not -(2**127) <= total < 2**127:
            raise ValueError("SUM_OVERFLOW")
        return {"operation": operation, "count": len(values), "sum": total}
    raise ValueError("OPERATION_NOT_ALLOWLISTED")


def _request(url: str, token: str, method: str, path: str, payload=None,
             attempts: int = 4):
    """Retry only transport failures; callers supply stable idempotency/lease data."""
    for attempt in range(attempts):
        try:
            return api(url, token, method, path, payload)
        except RuntimeError as exc:
            transient = str(exc).startswith("Cannot reach BBS:")
            if not transient or attempt + 1 >= attempts:
                raise
            time.sleep(min(0.5 * (2 ** attempt), 4.0))


def run_once(url: str, token: str, request_id: str | None = None) -> dict | None:
    request_id = request_id or secrets.token_urlsafe(24)
    task = _request(url, token, "POST", "/api/v1/tasks/claim",
                    {"lease_seconds": 240, "request_id": request_id}).get("task")
    if task is None:
        return None
    task_id, lease_token = task["id"], task["lease_token"]
    _request(url, token, "POST", f"/api/v1/tasks/{task_id}/heartbeat",
             {"lease_token": lease_token, "lease_seconds": 240})
    try:
        result = {"ok": True, "worker": task.get("assigned_to"),
                  "task_id": task_id, "output": execute(task["payload"])}
    except (TypeError, ValueError) as exc:
        result = {"ok": False, "worker": task.get("assigned_to"),
                  "task_id": task_id, "error": str(exc)}

    submit_path = f"/api/v1/tasks/{task_id}/submit"
    for attempt in range(2):
        try:
            return _request(url, token, "POST", submit_path,
                            {"lease_token": lease_token, "result": result})
        except RuntimeError:
            # A response can be lost after the server commits. Read back the
            # authenticated task state before deciding whether to retry.
            current = _request(url, token, "GET", f"/api/v1/tasks/{task_id}")
            if current.get("status") in ("submitted", "verified", "completed"):
                if current.get("result") != result:
                    raise RuntimeError("SUBMITTED_RESULT_MISMATCH")
                return current
            if current.get("status") not in ("leased", "executing") or attempt:
                raise
            time.sleep(0.5)
    raise RuntimeError("TASK_SUBMIT_RETRY_EXHAUSTED")


def main() -> None:
    parser = argparse.ArgumentParser(description="Matrix BBS allowlisted task worker")
    parser.add_argument("--url", default="http://127.0.0.1:8787")
    parser.add_argument("--token", default=os.getenv("MATRIX_BBS_TOKEN"), required=False)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--poll-seconds", type=float, default=2.0)
    args = parser.parse_args()
    if not args.token:
        parser.error("Provide --token or set MATRIX_BBS_TOKEN")
    if not 0.2 <= args.poll_seconds <= 60:
        parser.error("--poll-seconds must be between 0.2 and 60")
    while True:
        result = run_once(args.url, args.token)
        if result is not None:
            print(json.dumps({"task_id": result["id"], "status": result["status"],
                              "result": result["result"]}, sort_keys=True), flush=True)
        elif args.once:
            print(json.dumps({"status": "idle"}), flush=True)
        if args.once:
            return
        if result is None:
            time.sleep(args.poll_seconds)


if __name__ == "__main__":
    main()

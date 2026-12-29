#!/usr/bin/env python3
"""Expose one tightly allowlisted MatrixFlow unittest runner over MCP stdio."""
from __future__ import annotations

import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent
SUITES = {
    "test_task_queue": "test_task_queue",
    "test_worker_pool": "test_worker_pool",
    "test_task_worker": "test_task_worker",
}
TOOL_NAME = "run_allowed_matrixflow_tests"
MARKER_PASS = "MATRIXFLOW_SAFE_TEST_TOOL_PASS"
MARKER_FAIL = "MATRIXFLOW_SAFE_TEST_TOOL_FAIL"


def child_limits() -> None:
    resource.setrlimit(resource.RLIMIT_CPU, (60, 60))
    resource.setrlimit(resource.RLIMIT_AS, (2 * 1024**3, 2 * 1024**3))
    resource.setrlimit(resource.RLIMIT_FSIZE, (16 * 1024**2, 16 * 1024**2))
    resource.setrlimit(resource.RLIMIT_NOFILE, (64, 64))


def run_suite(suite: str) -> dict[str, Any]:
    if not isinstance(suite, str) or suite not in SUITES:
        raise ValueError("TEST_SUITE_NOT_ALLOWLISTED")
    module = SUITES[suite]
    argv = [sys.executable, "-m", "unittest", "-v", module]
    safe_env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "PYTHONIOENCODING": "utf-8",
        "PYTHONUNBUFFERED": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    started = time.perf_counter()
    try:
        completed = subprocess.run(
            argv,
            cwd=str(BASE_DIR),
            env=safe_env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=90,
            check=False,
            shell=False,
            close_fds=True,
            start_new_session=True,
            preexec_fn=child_limits,
        )
        elapsed = round(time.perf_counter() - started, 3)
        passed = completed.returncode == 0
        return {
            "marker": MARKER_PASS if passed else MARKER_FAIL,
            "status": "passed" if passed else "failed",
            "suite": suite,
            "module": module,
            "returncode": completed.returncode,
            "elapsed_seconds": elapsed,
            "output": (completed.stdout or "")[-12000:],
        }
    except subprocess.TimeoutExpired as exc:
        elapsed = round(time.perf_counter() - started, 3)
        partial = exc.stdout or ""
        if isinstance(partial, bytes):
            partial = partial.decode("utf-8", "replace")
        return {
            "marker": MARKER_FAIL,
            "status": "timed_out",
            "suite": suite,
            "module": module,
            "returncode": 124,
            "elapsed_seconds": elapsed,
            "output": str(partial)[-12000:],
        }


def tool_definition() -> dict[str, Any]:
    return {
        "name": TOOL_NAME,
        "title": "Run an allowlisted MatrixFlow test suite",
        "description": (
            "Run one fixed Python unittest module from the MatrixFlow BBS test "
            "directory. This is not a general shell. Accepted suites are "
            "test_task_queue, test_worker_pool and test_task_worker."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "suite": {
                    "type": "string",
                    "enum": list(SUITES),
                    "description": "Exact allowlisted test suite name.",
                }
            },
            "required": ["suite"],
            "additionalProperties": False,
        },
        "annotations": {
            "readOnlyHint": False,
            "destructiveHint": False,
            "idempotentHint": True,
            "openWorldHint": False,
        },
    }


def call_tool(name: str, arguments: Any) -> dict[str, Any]:
    if name != TOOL_NAME:
        raise ValueError("MCP_TOOL_NOT_ALLOWLISTED")
    if not isinstance(arguments, dict) or set(arguments) != {"suite"}:
        raise ValueError("TOOL_ARGUMENTS_INVALID")
    return run_suite(arguments["suite"])


def handle_message(message: Any) -> dict[str, Any] | None:
    if not isinstance(message, dict) or message.get("jsonrpc") != "2.0":
        return {
            "jsonrpc": "2.0",
            "id": message.get("id") if isinstance(message, dict) else None,
            "error": {"code": -32600, "message": "Invalid JSON-RPC request"},
        }
    method = message.get("method")
    request_id = message.get("id")
    params = message.get("params") or {}
    if method == "notifications/initialized":
        return None
    if method == "initialize":
        requested = params.get("protocolVersion")
        return {
            "jsonrpc": "2.0",
            "id": request_id,
            "result": {
                "protocolVersion": requested if isinstance(requested, str) else "2024-11-05",
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": "matrixflow-safe-test-tools", "version": "1.0.0"},
                "instructions": "Only run fixed suites advertised by tools/list. No general-purpose shell is provided.",
            },
        }
    if method == "ping":
        return {"jsonrpc": "2.0", "id": request_id, "result": {}}
    if method == "tools/list":
        return {
            "jsonrpc": "2.0",
            "id": request_id,
            "result": {"tools": [tool_definition()]},
        }
    if method == "tools/call":
        try:
            result = call_tool(params.get("name"), params.get("arguments"))
            is_error = result.get("status") != "passed"
        except Exception as exc:
            result = {
                "status": "rejected",
                "error": type(exc).__name__,
                "message": str(exc),
            }
            is_error = True
        return {
            "jsonrpc": "2.0",
            "id": request_id,
            "result": {
                "content": [{"type": "text", "text": json.dumps(result, sort_keys=True)}],
                "structuredContent": result,
                "isError": is_error,
            },
        }
    if request_id is None:
        return None
    return {
        "jsonrpc": "2.0",
        "id": request_id,
        "error": {"code": -32601, "message": "Method not found"},
    }


def main() -> int:
    for line in sys.stdin:
        if len(line) > 1_048_576:
            continue
        try:
            message = json.loads(line)
            response = handle_message(message)
        except Exception as exc:
            response = {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32700, "message": "Parse error", "data": str(exc)[:200]},
            }
        if response is not None:
            sys.stdout.write(json.dumps(response, separators=(",", ":"), ensure_ascii=False) + "\n")
            sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

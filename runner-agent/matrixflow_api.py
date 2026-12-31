#!/usr/bin/env python3
"""Small authenticated client for the MatrixFlow ephemeral collaboration coordinator.

The bearer token is read only from MF_TOKEN in the process environment. It is
never printed or included in diagnostics. This client intentionally supports
only the narrow messages/files/status/completion API used by this experiment.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

def config() -> tuple[str, str, str]:
    endpoint = os.environ.get("MF_ENDPOINT", "").rstrip("/")
    token = os.environ.get("MF_TOKEN", "")
    agent = os.environ.get("AGENT_ID", "")
    if not endpoint or not token or not agent:
        raise SystemExit("MF_ENDPOINT, MF_TOKEN and AGENT_ID are required in the environment")
    return endpoint, token, agent

def request(method: str, path: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
    endpoint, token, _ = config()
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(
        endpoint + path,
        data=data,
        method=method,
        headers={
            "Authorization": "Bearer " + token,
            "Accept": "application/json",
            "Content-Type": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=20) as response:
            raw = response.read()
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:500]
        raise RuntimeError(f"coordinator returned HTTP {exc.code}: {detail}") from None
    except urllib.error.URLError as exc:
        raise RuntimeError(f"coordinator connection failed: {exc.reason}") from None
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        raise RuntimeError("coordinator returned invalid JSON") from None
    if not isinstance(value, dict):
        raise RuntimeError("coordinator returned a non-object JSON response")
    return value

def remote_path(path: str) -> str:
    clean = pathlib.PurePosixPath(path)
    if not path or clean.is_absolute() or ".." in clean.parts:
        raise SystemExit("remote path must be relative and must not contain '..'")
    return urllib.parse.quote(path, safe="/")

def cmd_read(args: argparse.Namespace) -> None:
    data = request("GET", "/files/" + remote_path(args.remote))
    content = data.get("content")
    if not isinstance(content, str):
        raise RuntimeError("remote file response did not contain text content")
    target = pathlib.Path(args.local)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    print(f"read {args.remote} -> {args.local} ({len(content.encode('utf-8'))} bytes)")

def cmd_write(args: argparse.Namespace) -> None:
    remote_path(args.remote)
    content = pathlib.Path(args.local).read_text(encoding="utf-8")
    result = request("POST", "/files", {"path": args.remote, "content": content})
    print(json.dumps({"saved": result.get("saved"), "path": result.get("path"), "bytes": result.get("bytes")}))

def cmd_messages(args: argparse.Namespace) -> None:
    result = request("GET", "/messages")
    raw = json.dumps(result, indent=2)
    if args.local:
        pathlib.Path(args.local).write_text(raw + "\n", encoding="utf-8")
        print(f"saved coordinator messages -> {args.local}")
    else:
        print(raw)

def cmd_message(args: argparse.Namespace) -> None:
    _, _, agent = config()
    result = request("POST", "/messages", {"agent": agent, "text": args.text})
    print(json.dumps({"accepted": result.get("accepted"), "agent": agent}))

def cmd_wait(args: argparse.Namespace) -> None:
    paths = [remote_path(p) for p in args.remote]
    started = time.monotonic()
    deadline = started + args.timeout
    missing = list(args.remote)
    while time.monotonic() < deadline:
        missing = []
        for original, encoded in zip(args.remote, paths):
            try:
                result = request("GET", "/files/" + encoded)
                if not isinstance(result.get("content"), str):
                    missing.append(original)
            except RuntimeError as exc:
                if "HTTP 404" in str(exc):
                    missing.append(original)
                else:
                    raise
        if not missing:
            print("available: " + ", ".join(args.remote))
            return
        if int(time.monotonic() - started) % 30 < args.interval:
            print("waiting for: " + ", ".join(missing), flush=True)
        time.sleep(args.interval)
    raise SystemExit("timed out waiting for shared files: " + ", ".join(missing))

def cmd_complete(_: argparse.Namespace) -> None:
    _, _, agent = config()
    result = request("POST", "/complete", {"agent": agent})
    print(json.dumps({"completed": result.get("completed"), "agent": agent}))

def cmd_status(_: argparse.Namespace) -> None:
    print(json.dumps(request("GET", "/status"), indent=2))

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("read", help="download a shared file to a local path")
    p.add_argument("remote")
    p.add_argument("local")
    p.set_defaults(func=cmd_read)
    p = sub.add_parser("write", help="upload a local file to the shared workspace")
    p.add_argument("remote")
    p.add_argument("local")
    p.set_defaults(func=cmd_write)
    p = sub.add_parser("messages", help="fetch the coordinator message log")
    p.add_argument("local", nargs="?")
    p.set_defaults(func=cmd_messages)
    p = sub.add_parser("message", help="post one progress or result message")
    p.add_argument("text")
    p.set_defaults(func=cmd_message)
    p = sub.add_parser("wait", help="wait until peer deliverables appear")
    p.add_argument("remote", nargs="+")
    p.add_argument("--timeout", type=int, default=1200)
    p.add_argument("--interval", type=int, default=5)
    p.set_defaults(func=cmd_wait)
    p = sub.add_parser("complete", help="register this agent as complete")
    p.set_defaults(func=cmd_complete)
    p = sub.add_parser("status", help="read coordinator status")
    p.set_defaults(func=cmd_status)
    args = parser.parse_args()
    try:
        args.func(args)
    except (OSError, RuntimeError) as exc:
        print(f"matrixflow_api: {exc}", file=sys.stderr)
        return 1
    return 0

if __name__ == "__main__":
    raise SystemExit(main())

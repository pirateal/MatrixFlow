#!/usr/bin/env python3
"""Authenticated client for the run-scoped MatrixFlow collaboration circuit.

Registration uses a short-lived GitHub Actions OIDC assertion. The coordinator
then issues a role-scoped session key. Every API request has an HMAC, timestamp
and one-use nonce. Long-running child processes are supervised by heartbeats.
"""
from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import os
import pathlib
import secrets
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any


class CoordinatorUnavailable(RuntimeError):
    pass


def endpoint_and_agent() -> tuple[str, str]:
    endpoint = os.environ.get("MF_ENDPOINT", "").rstrip("/")
    agent = os.environ.get("AGENT_ID", "")
    if not endpoint or not agent:
        raise SystemExit("MF_ENDPOINT and AGENT_ID are required")
    return endpoint, agent


def session_file() -> pathlib.Path:
    agent = os.environ.get("AGENT_ID", "")
    root = pathlib.Path(os.environ.get("RUNNER_TEMP", pathlib.Path.home()))
    return pathlib.Path(os.environ.get("MF_SESSION_FILE", root / f"matrixflow-session-{agent}.json"))


def load_session() -> tuple[str, str, bytes]:
    endpoint, agent = endpoint_and_agent()
    path = session_file()
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        if value.get("agent") != agent or value.get("endpoint") != endpoint:
            raise ValueError("session identity does not match current job")
        return endpoint, agent, str(value["session_token"]).encode("utf-8")
    except Exception as exc:
        raise SystemExit("agent session is missing or invalid; run the register command first") from exc


def oidc_token() -> str:
    url = os.environ.get("ACTIONS_ID_TOKEN_REQUEST_URL", "")
    request_token = os.environ.get("ACTIONS_ID_TOKEN_REQUEST_TOKEN", "")
    if not url or not request_token:
        raise SystemExit("GitHub Actions OIDC is unavailable; grant id-token: write")
    separator = "&" if "?" in url else "?"
    request = urllib.request.Request(
        url + separator + urllib.parse.urlencode({"audience": "matrixflow-agent-collab"}),
        headers={"Authorization": "Bearer " + request_token, "Accept": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=8) as response:
            value = json.loads(response.read())
        token = value.get("value")
        if not isinstance(token, str) or not token:
            raise ValueError("OIDC response did not contain a token")
        return token
    except Exception as exc:
        raise CoordinatorUnavailable("could not obtain GitHub Actions OIDC assertion") from exc


def _mac(secret: bytes, method: str, path: str, timestamp: str, nonce: str, body: bytes) -> str:
    digest = hashlib.sha256(body).hexdigest()
    message = "\n".join((method.upper(), path, timestamp, nonce, digest)).encode("utf-8")
    return hmac.new(secret, message, hashlib.sha256).hexdigest()


def request(method: str, path: str, body: dict[str, Any] | None = None, *, retries: int = 3) -> dict[str, Any]:
    endpoint, agent, secret = load_session()
    payload = json.dumps(body, separators=(",", ":"), sort_keys=True).encode("utf-8") if body is not None else b""
    last_error = None
    for attempt in range(retries + 1):
        timestamp = str(int(time.time()))
        nonce = secrets.token_urlsafe(18)
        headers = {
            "Accept": "application/json",
            "Content-Type": "application/json",
            "X-MF-Agent": agent,
            "X-MF-Timestamp": timestamp,
            "X-MF-Nonce": nonce,
            "X-MF-Signature": _mac(secret, method, path, timestamp, nonce, payload),
        }
        req = urllib.request.Request(endpoint + path, data=payload if method.upper() != "GET" else None, method=method.upper(), headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=5) as response:
                raw = response.read()
            value = json.loads(raw)
            if not isinstance(value, dict):
                raise CoordinatorUnavailable("coordinator returned a non-object JSON response")
            return value
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:500]
            # Cloudflare Quick Tunnels can briefly return gateway errors while
            # the edge reconnects to the coordinator origin. Retry a fresh
            # signed request (new nonce/timestamp) with bounded backoff.
            if exc.code in (408, 425, 429, 500, 502, 503, 504, 520, 521, 522, 523, 524, 530) and attempt < retries:
                last_error = CoordinatorUnavailable(f"coordinator HTTP {exc.code}: {detail}")
                time.sleep(min(4.0, 0.5 * (2 ** attempt)))
                continue
            raise CoordinatorUnavailable(f"coordinator rejected request (HTTP {exc.code}): {detail}") from None
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            last_error = CoordinatorUnavailable(f"coordinator connection failed: {exc}")
            if attempt < retries:
                time.sleep(0.5 * (attempt + 1))
                continue
    raise last_error or CoordinatorUnavailable("coordinator request failed")


def register() -> None:
    endpoint, agent = endpoint_and_agent()
    token = oidc_token()
    data = json.dumps({"agent": agent, "oidc_token": token}, separators=(",", ":")).encode("utf-8")
    req = urllib.request.Request(
        endpoint + "/register",
        data=data,
        method="POST",
        headers={"Accept": "application/json", "Content-Type": "application/json"},
    )
    # Quick Tunnel DNS and edge routing can take a short time to settle after
    # the bootstrap artifact is published. Retry only transport/transient
    # gateway failures; a 4xx identity rejection remains immediate.
    deadline = time.monotonic() + 60
    attempt = 0
    result = None
    last_error = None
    while time.monotonic() < deadline:
        attempt += 1
        try:
            with urllib.request.urlopen(req, timeout=10) as response:
                result = json.loads(response.read())
            break
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:500]
            if exc.code not in (408, 425, 429, 500, 502, 503, 504, 530):
                raise CoordinatorUnavailable(f"coordinator admission rejected (HTTP {exc.code}): {detail}") from None
            last_error = CoordinatorUnavailable(f"coordinator admission gateway error (HTTP {exc.code}): {detail}")
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_error = CoordinatorUnavailable(f"coordinator transport unavailable: {exc}")
        if time.monotonic() < deadline:
            time.sleep(min(3, max(0.2, deadline - time.monotonic())))
    if result is None:
        raise CoordinatorUnavailable(f"coordinator registration deadline expired after {attempt} attempts: {last_error}")
    if result.get("agent") != agent or not result.get("session_token") or not result.get("epoch"):
        raise CoordinatorUnavailable("coordinator returned an invalid agent session")
    target = session_file()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps({
        "endpoint": endpoint,
        "agent": agent,
        "session_token": result["session_token"],
        "epoch": result["epoch"],
    }), encoding="utf-8")
    try:
        target.chmod(0o600)
    except OSError:
        pass
    print(json.dumps({
        "registered": agent,
        "epoch": result["epoch"],
        "heartbeat_ttl_seconds": result.get("heartbeat_ttl_seconds"),
        "state": result.get("state"),
    }))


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
    result = request("POST", "/messages", {"text": args.text})
    print(json.dumps({"accepted": result.get("accepted"), "agent": os.environ["AGENT_ID"]}))


def cmd_state(args: argparse.Namespace) -> None:
    result = request("POST", "/state", {
        "state": args.state,
        "detail": args.detail,
        "waiting_for": args.waiting_for or [],
    })
    print(json.dumps(result))


def cmd_wait(args: argparse.Namespace) -> None:
    paths = [remote_path(p) for p in args.remote]
    owners = sorted({p.split("/", 1)[0].removeprefix("agent-") for p in args.remote if p.startswith("agent-")})
    request("POST", "/state", {
        "state": "WAITING",
        "detail": "waiting for shared deliverables",
        "waiting_for": owners,
    })
    deadline = time.monotonic() + args.timeout
    missing = list(args.remote)
    while time.monotonic() < deadline:
        status = request("GET", "/status")
        if status.get("mission") != "RUNNING":
            raise SystemExit("collaboration generation stopped: " + str(status.get("abort_reason", status.get("mission"))))
        agents = status.get("agents", {})
        for owner in owners:
            peer = agents.get(owner, {})
            if peer.get("state") in ("FAILED", "EXPIRED", "STOPPED"):
                raise SystemExit(f"dependency agent {owner} is {peer.get('state')}: {peer.get('failure') or peer.get('detail')}")
        missing = []
        for original, encoded in zip(args.remote, paths):
            try:
                result = request("GET", "/files/" + encoded, retries=0)
                if not isinstance(result.get("content"), str):
                    missing.append(original)
            except CoordinatorUnavailable as exc:
                if "HTTP 404" in str(exc):
                    missing.append(original)
                else:
                    raise
        if not missing:
            request("POST", "/state", {"state": "WORKING", "detail": "all required peer deliverables are available"})
            print("available: " + ", ".join(args.remote))
            return
        print("waiting for: " + ", ".join(missing), flush=True)
        time.sleep(args.interval)
    raise SystemExit("bounded wait expired for shared files: " + ", ".join(missing))


def cmd_complete(_: argparse.Namespace) -> None:
    result = request("POST", "/complete", {})
    print(json.dumps({"mission": result.get("mission"), "agent": os.environ["AGENT_ID"], "state": result.get("state")}))


def cmd_fail(args: argparse.Namespace) -> None:
    try:
        result = request("POST", "/fail", {"reason": args.reason})
        print(json.dumps({"failed": True, "mission": result.get("mission"), "agent": os.environ["AGENT_ID"]}))
    except Exception as exc:
        print(f"could not report failure over coordinator circuit: {exc}", file=sys.stderr)
        raise


def cmd_heartbeat(_: argparse.Namespace) -> None:
    result = request("POST", "/heartbeat", {})
    if not result.get("accepted") or result.get("mission") != "RUNNING":
        raise CoordinatorUnavailable("coordinator has fenced this agent generation")
    print(json.dumps(result))


def _terminate(child: subprocess.Popen, grace: float = 4.0) -> None:
    """Terminate the whole supervised process tree, not just its shell parent."""
    if child.poll() is not None:
        return
    try:
        os.killpg(child.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        child.wait(timeout=grace)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(child.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        child.wait(timeout=2)


def cmd_guard(args: argparse.Namespace) -> None:
    command = list(args.command)
    if command and command[0] == "--":
        command = command[1:]
    if not command:
        raise SystemExit("guard requires a command after --")
    request("POST", "/state", {"state": "WORKING", "detail": "supervising: " + " ".join(command[:4])[:250]})
    child = subprocess.Popen(command, start_new_session=True)
    started = time.monotonic()
    next_heartbeat = started
    consecutive_failures = 0
    try:
        while child.poll() is None:
            now = time.monotonic()
            if now >= next_heartbeat:
                try:
                    heartbeat = request("POST", "/heartbeat", {}, retries=1)
                    if not heartbeat.get("accepted") or heartbeat.get("mission") != "RUNNING":
                        _terminate(child)
                        raise SystemExit("coordinator fenced this generation: " + str(heartbeat.get("mission")))
                    status = request("GET", "/status", retries=1)
                    if status.get("mission") != "RUNNING":
                        _terminate(child)
                        raise SystemExit("coordinator fenced this generation: " + str(status.get("abort_reason", status.get("mission"))))
                    consecutive_failures = 0
                except Exception as exc:
                    consecutive_failures += 1
                    print(f"communication circuit failure {consecutive_failures}/{args.failure_threshold}: {exc}", file=sys.stderr, flush=True)
                    if consecutive_failures >= args.failure_threshold:
                        _terminate(child)
                        try:
                            request("POST", "/fail", {"reason": "communication circuit OPEN after repeated coordinator failures"}, retries=0)
                        except Exception:
                            pass
                        raise CoordinatorUnavailable("communication circuit OPEN; child process stopped")
                next_heartbeat = time.monotonic() + args.interval
            if time.monotonic() - started > args.timeout:
                _terminate(child)
                raise TimeoutError(f"supervised command exceeded {args.timeout} seconds")
            time.sleep(1)
        code = child.returncode
        if code != 0:
            try:
                request("POST", "/fail", {"reason": f"supervised command exited with status {code}"}, retries=0)
            except Exception:
                pass
        raise SystemExit(code)
    finally:
        if child.poll() is None:
            _terminate(child)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("register", help="authenticate this job with GitHub Actions OIDC")
    p.set_defaults(func=lambda _args: register())

    p = sub.add_parser("read", help="download a shared file")
    p.add_argument("remote")
    p.add_argument("local")
    p.set_defaults(func=cmd_read)

    p = sub.add_parser("write", help="upload a shared file")
    p.add_argument("remote")
    p.add_argument("local")
    p.set_defaults(func=cmd_write)

    p = sub.add_parser("messages", help="fetch the message log")
    p.add_argument("local", nargs="?")
    p.set_defaults(func=cmd_messages)

    p = sub.add_parser("message", help="post a progress or result message")
    p.add_argument("text")
    p.set_defaults(func=cmd_message)

    p = sub.add_parser("state", help="change the agent state")
    p.add_argument("state", choices=("STARTING", "WORKING", "WAITING", "PROCESSING", "COMPLETED", "FAILED"))
    p.add_argument("--detail", default="")
    p.add_argument("--waiting-for", action="append")
    p.set_defaults(func=cmd_state)

    p = sub.add_parser("wait", help="wait for peer files with a bounded deadline and failure detection")
    p.add_argument("remote", nargs="+")
    p.add_argument("--timeout", type=int, default=240)
    p.add_argument("--interval", type=int, default=5)
    p.set_defaults(func=cmd_wait)

    p = sub.add_parser("complete", help="register successful completion")
    p.set_defaults(func=cmd_complete)

    p = sub.add_parser("fail", help="report a terminal agent failure")
    p.add_argument("reason")
    p.set_defaults(func=cmd_fail)

    p = sub.add_parser("heartbeat", help="send one heartbeat")
    p.set_defaults(func=cmd_heartbeat)

    p = sub.add_parser("guard", help="run a child command while supervising coordinator liveness")
    p.add_argument("--interval", type=int, default=10)
    p.add_argument("--failure-threshold", type=int, default=3)
    p.add_argument("--timeout", type=int, default=900)
    p.add_argument("command", nargs=argparse.REMAINDER)
    p.set_defaults(func=cmd_guard)

    p = sub.add_parser("status", help="read coordinator state")
    p.set_defaults(func=lambda _args: print(json.dumps(request("GET", "/status"), indent=2)))

    args = parser.parse_args()
    try:
        args.func(args)
    except SystemExit:
        raise
    except (OSError, RuntimeError, CoordinatorUnavailable, TimeoutError) as exc:
        print(f"matrixflow_api: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

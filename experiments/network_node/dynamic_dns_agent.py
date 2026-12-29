#!/usr/bin/env python3
"""Long-running change-only Dynamic DNS monitor for a reachable MatrixFlow host.

Run this on a persistent controller endpoint, not on ephemeral GitHub-hosted
runners. It requires two consecutive 2-of-3 public-IP consensus observations
before changing DNS and only writes a record when the address has changed.
The state file contains no provider credential.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from dataclasses import asdict
from pathlib import Path
from typing import Callable

import dynamic_dns


class AgentError(RuntimeError):
    pass


def _load_state(path: Path, provider: str, hostname: str, version: int) -> dict:
    if not path.exists():
        return {
            "schema": 1,
            "provider": provider,
            "hostname": hostname,
            "ip_version": version,
            "last_successful_ip": None,
            "last_update_at": None,
            "last_attempt_at": None,
            "candidate_ip": None,
            "candidate_observations": 0,
            "last_observation_at": None,
            "status": "initial",
            "last_error": None,
        }
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise AgentError("could not read DDNS state file") from exc
    if not isinstance(state, dict) or state.get("schema") != 1:
        raise AgentError("DDNS state file schema is invalid")
    if (state.get("provider") != provider or state.get("hostname") != hostname
            or state.get("ip_version") != version):
        raise AgentError("DDNS state belongs to a different provider/hostname/IP family")
    return state


def _save_state(path: Path, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    try:
        os.chmod(path.parent, 0o700)
    except OSError:
        pass
    fd, temp_name = tempfile.mkstemp(prefix=".ddns-", suffix=".tmp",
                                     dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(state, stream, sort_keys=True, separators=(",", ":"))
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.chmod(temp_name, 0o600)
        os.replace(temp_name, path)
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass
        try:
            dir_fd = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
        except OSError:
            pass
    finally:
        try:
            os.unlink(temp_name)
        except FileNotFoundError:
            pass


def observe_once(
    *,
    provider: str,
    hostname: str,
    version: int,
    state_file: str | Path,
    confirm_observations: int = 2,
    min_update_interval: int = 120,
    dry_run: bool = False,
    now: Callable[[], float] = time.time,
    detect: Callable[[int], str] = dynamic_dns.detect_public_ip,
    update_fn: Callable[[str, str, str], dynamic_dns.UpdateResult] = dynamic_dns.update,
) -> dict:
    if confirm_observations < 1 or confirm_observations > 10:
        raise AgentError("confirm_observations must be in 1..10")
    if min_update_interval < 0 or min_update_interval > 86400:
        raise AgentError("min_update_interval must be in 0..86400")
    path = Path(state_file)
    state = _load_state(path, provider, hostname, version)
    current_time = float(now())
    address = dynamic_dns.validate_address(detect(version), version)

    state["last_observation_at"] = int(current_time)
    state["last_error"] = None

    if address == state.get("last_successful_ip"):
        state["candidate_ip"] = None
        state["candidate_observations"] = 0
        state["status"] = "stable"
        if not dry_run:
            _save_state(path, state)
        return {
            "status": "stable",
            "provider": provider,
            "hostname": hostname,
            "address": address,
            "observations": 0,
            "changed": False,
        }

    if address != state.get("candidate_ip"):
        state["candidate_ip"] = address
        state["candidate_observations"] = 1
    else:
        state["candidate_observations"] = int(state.get("candidate_observations", 0)) + 1

    observations = state["candidate_observations"]
    if observations < confirm_observations:
        state["status"] = "debouncing"
        if not dry_run:
            _save_state(path, state)
        return {
            "status": "debouncing",
            "provider": provider,
            "hostname": hostname,
            "address": address,
            "observations": observations,
            "required_observations": confirm_observations,
            "changed": False,
        }

    last_attempt = state.get("last_attempt_at")
    if (last_attempt is not None
            and current_time - float(last_attempt) < min_update_interval):
        state["status"] = "rate_limited"
        if not dry_run:
            _save_state(path, state)
        return {
            "status": "rate_limited",
            "provider": provider,
            "hostname": hostname,
            "address": address,
            "observations": observations,
            "changed": False,
        }

    if dry_run:
        return {
            "status": "dry_run_ready",
            "provider": provider,
            "hostname": hostname,
            "address": address,
            "observations": observations,
            "changed": False,
        }

    state["last_attempt_at"] = int(current_time)
    state["status"] = "updating"
    _save_state(path, state)
    try:
        result = update_fn(provider, hostname, address)
    except Exception as exc:
        # Store only the exception type to avoid leaking provider URLs or credentials.
        state["status"] = "error"
        state["last_error"] = type(exc).__name__
        _save_state(path, state)
        raise AgentError("provider update failed: " + type(exc).__name__) from None

    state["last_successful_ip"] = address
    state["last_update_at"] = int(current_time)
    state["candidate_ip"] = None
    state["candidate_observations"] = 0
    state["status"] = result.status
    state["last_error"] = None
    _save_state(path, state)
    return {
        "status": result.status,
        "provider": provider,
        "hostname": hostname,
        "address": address,
        "observations": observations,
        "changed": result.changed,
        "detail": result.detail,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", choices=sorted(dynamic_dns.PROVIDERS), required=True)
    parser.add_argument("--hostname", required=True)
    parser.add_argument("--version", type=int, choices=(4, 6), default=4)
    parser.add_argument("--state-file", default="/var/lib/matrixflow-ddns/state.json")
    parser.add_argument("--interval", type=int, default=300)
    parser.add_argument("--confirm-observations", type=int, default=2)
    parser.add_argument("--min-update-interval", type=int, default=120)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if args.interval < 30 or args.interval > 86400:
        parser.error("--interval must be in 30..86400 seconds")
    try:
        while True:
            try:
                result = observe_once(
                    provider=args.provider,
                    hostname=args.hostname,
                    version=args.version,
                    state_file=args.state_file,
                    confirm_observations=args.confirm_observations,
                    min_update_interval=args.min_update_interval,
                    dry_run=args.dry_run,
                )
                print(json.dumps(result, sort_keys=True), flush=True)
            except (AgentError, dynamic_dns.DDNSError) as exc:
                print(json.dumps({"status": "error", "detail": str(exc)[:180]}),
                      file=sys.stderr, flush=True)
            if args.once:
                return 0
            time.sleep(args.interval)
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    raise SystemExit(main())

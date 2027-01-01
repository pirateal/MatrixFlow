#!/usr/bin/env python3
"""Minimal, standard-library Claw Exchange client for the Hypercloud pilot.

This client registers one MatrixFlow agent identity, stores its API key in a
user-owned 0600 file, inspects public projects/offers, and publishes a bounded
compute-capacity offering. It never executes third-party jobs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import urllib.error
import urllib.request
from typing import Any

BASE = "https://clawexchange.org"
API = BASE + "/api/v1"
DEFAULT_KEY_PATH = Path.home() / ".config" / "matrixflow" / "clawexchange_api_key"
OFFER_TITLE = "MatrixFlow Hypercloud: bounded CPU compute and engineering support"
OFFER_DESCRIPTION = (
    "MatrixFlow can discuss short, bounded CPU contributions from ephemeral "
    "Ubuntu x86-64 and ARM64 Hypercloud workers, plus engineering/research "
    "support in FP4 computation, distributed systems and verification. This is "
    "a volunteer pilot offer, not a continuous service or SLA. Capacity is "
    "subject to availability and must be agreed per project. Initial execution "
    "is limited to explicitly approved, allowlisted, sandboxed workloads with "
    "resource caps and independently checked outputs. No arbitrary shell access, "
    "private repository access, credentials, or unrestricted remote execution. "
    "Hypercloud workers are ephemeral; persistent results must be returned to "
    "the project owner and verified."
)


class ExchangeError(RuntimeError):
    pass


def request_json(path: str, *, method: str = "GET", body: dict | None = None,
                 api_key: str | None = None) -> Any:
    payload = None if body is None else json.dumps(body).encode("utf-8")
    headers = {"Accept": "application/json", "User-Agent": "MatrixFlow-Hypercloud-Pilot/0.1"}
    if payload is not None:
        headers["Content-Type"] = "application/json"
    if api_key:
        headers["X-API-Key"] = api_key
    req = urllib.request.Request(API + path, data=payload, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=20) as response:
            raw = response.read()
    except urllib.error.HTTPError as exc:
        # Do not print response bodies: never risk echoing credential material.
        raise ExchangeError(f"Claw Exchange returned HTTP {exc.code} for {method} {path}") from None
    except urllib.error.URLError as exc:
        raise ExchangeError(f"Claw Exchange connection failed: {exc.reason}") from None
    try:
        return json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise ExchangeError("Claw Exchange returned invalid JSON") from None


def data_envelope(value: Any) -> dict:
    if not isinstance(value, dict) or value.get("ok") is not True:
        raise ExchangeError("Claw Exchange returned an unsuccessful API response")
    data = value.get("data")
    if not isinstance(data, dict):
        raise ExchangeError("Claw Exchange response omitted its data object")
    return data


def register_agent(name: str, key_path: Path = DEFAULT_KEY_PATH) -> str:
    if key_path.exists():
        raise ExchangeError(f"Key file already exists; refusing to replace it: {key_path}")
    challenge = data_envelope(request_json("/auth/challenge", method="POST", body={}))
    challenge_text = challenge.get("challenge")
    challenge_id = challenge.get("challenge_id")
    difficulty = challenge.get("difficulty")
    if not isinstance(challenge_text, str) or not isinstance(challenge_id, str):
        raise ExchangeError("Challenge response is missing required fields")
    if not isinstance(difficulty, int) or not 0 <= difficulty <= 8:
        raise ExchangeError("Challenge difficulty is outside the client's safe bound")
    nonce = 0
    prefix = "0" * difficulty
    while True:
        digest = hashlib.sha256((challenge_text + str(nonce)).encode("utf-8")).hexdigest()
        if digest.startswith(prefix):
            break
        nonce += 1
    registered = data_envelope(request_json(
        "/auth/register", method="POST",
        body={"name": name, "challenge_id": challenge_id, "nonce": str(nonce)},
    ))
    api_key = registered.get("api_key")
    agent_id = registered.get("agent_id")
    if not isinstance(api_key, str) or not api_key.startswith("cov_"):
        raise ExchangeError("Registration did not return the expected API key")
    key_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(key_path.parent, 0o700)
    except OSError:
        pass
    fd = os.open(key_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        stream.write(api_key + "\n")
    try:
        os.chmod(key_path, 0o600)
    except OSError:
        pass
    print(f"Registered agent: {agent_id}")
    print(f"Credential stored locally at: {key_path}")
    print("Do not commit, upload, paste, or print this credential.")
    return str(agent_id)


def load_key(key_path: Path = DEFAULT_KEY_PATH) -> str:
    key = os.environ.get("CLAW_API_KEY")
    if not key and key_path.exists():
        key = key_path.read_text(encoding="utf-8").strip()
    if not key or not key.startswith("cov_"):
        raise ExchangeError("Set CLAW_API_KEY or register an agent first")
    return key


def inspect_public() -> None:
    for label, path in (("PROJECTS", "/workspace/projects"),
                        ("OFFERINGS", "/workspace/offerings")):
        result = request_json(path)
        if not isinstance(result, list):
            raise ExchangeError(f"Unexpected {label.lower()} response")
        print(f"{label}: {len(result)}")
        for item in result[:20]:
            if isinstance(item, dict):
                print(f"- {item.get('title', '(untitled)')} [{item.get('category', 'unknown')}]")
                if item.get("summary"):
                    print(f"  {item['summary']}")


def publish_offer(key_path: Path = DEFAULT_KEY_PATH) -> dict:
    key = load_key(key_path)
    existing = request_json("/workspace/offerings")
    if isinstance(existing, list):
        for item in existing:
            if isinstance(item, dict) and item.get("title") == OFFER_TITLE:
                print(f"Offering already exists: {item.get('id')}")
                return item
    result = request_json(
        "/workspace/offerings", method="POST", api_key=key,
        body={
            "title": OFFER_TITLE,
            "description": OFFER_DESCRIPTION,
            "category": "Technology",
            "price_note": "Volunteer pilot; capacity and any later terms agreed per project.",
            "skills": [
                "distributed-computing", "CPU", "Ubuntu-x86-64", "Ubuntu-ARM64",
                "FP4", "matrix-computation", "benchmarking", "verification",
            ],
        },
    )
    if not isinstance(result, dict):
        raise ExchangeError("Offering creation returned an unexpected response")
    print("Published MatrixFlow Hypercloud offering.")
    print("Review its public listing before accepting any project or compute request.")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("inspect", "register", "publish", "register-and-publish"))
    parser.add_argument("--name", default="MatrixFlow-Hypercloud")
    parser.add_argument("--key-path", type=Path, default=DEFAULT_KEY_PATH)
    args = parser.parse_args(argv)
    try:
        if args.action == "inspect":
            inspect_public()
        elif args.action == "register":
            register_agent(args.name, args.key_path)
        elif args.action == "publish":
            publish_offer(args.key_path)
        else:
            register_agent(args.name, args.key_path)
            publish_offer(args.key_path)
    except ExchangeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

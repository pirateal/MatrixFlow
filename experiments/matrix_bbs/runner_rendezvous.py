#!/usr/bin/env python3
"""Run-scoped, RSA-OAEP encrypted rendezvous for two Matrix BBS agent tokens.

Public keys and encrypted tokens travel in comments on a unique workflow issue.
Private keys and plaintext bearer tokens remain only on their originating
ephemeral GitHub runner. Comments are accepted only from github-actions[bot].
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import subprocess
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

AGENTS = {"AGENT-01", "AGENT-02"}
BOT_LOGIN = "github-actions[bot]"
KEY_MARKER = "MATRIXFLOW_BBS_KEY_V1"
TOKEN_MARKER = "MATRIXFLOW_BBS_TOKEN_V1"


def _identity() -> tuple[str, str, str]:
    token = os.getenv("GITHUB_TOKEN", "")
    repo = os.getenv("GITHUB_REPOSITORY", "")
    run_id = os.getenv("GITHUB_RUN_ID", "")
    if not token or "/" not in repo or not run_id:
        raise RuntimeError("GITHUB_TOKEN, GITHUB_REPOSITORY and GITHUB_RUN_ID are required")
    return token, repo, run_id


class IssueComments:
    def __init__(self, issue_number: int):
        token, repo, self.run_id = _identity()
        if issue_number <= 0:
            raise ValueError("issue number must be positive")
        self.base = f"https://api.github.com/repos/{repo}/issues/{issue_number}/comments"
        self.token = token

    def _request(self, url: str, method: str = "GET", payload: dict | None = None):
        data = json.dumps(payload).encode() if payload is not None else None
        request = urllib.request.Request(
            url,
            data=data,
            method=method,
            headers={
                "Authorization": "Bearer " + self.token,
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28",
                "Content-Type": "application/json",
                "User-Agent": "MatrixFlow-ephemeral-agent-rendezvous",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=20) as response:
                raw = response.read()
                return json.loads(raw) if raw else None
        except urllib.error.HTTPError as exc:
            raise RuntimeError(f"GitHub issue rendezvous HTTP {exc.code}") from exc

    def list_all(self) -> list[dict]:
        result: list[dict] = []
        for page in range(1, 21):
            url = self.base + "?" + urllib.parse.urlencode({
                "per_page": 100, "page": page,
            })
            batch = self._request(url)
            if not isinstance(batch, list):
                raise RuntimeError("GitHub issue comments response is invalid")
            result.extend(batch)
            if len(batch) < 100:
                break
        return result

    def post(self, body: str) -> None:
        self._request(self.base, "POST", {"body": body})

    def find(self, marker: str, agent: str) -> str | None:
        prefix = f"{marker}|{self.run_id}|{agent}|"
        matches = []
        for comment in self.list_all():
            user = comment.get("user") or {}
            if user.get("login") != BOT_LOGIN:
                continue
            body = comment.get("body") or ""
            for line in body.splitlines():
                if line.startswith(prefix):
                    matches.append(line[len(prefix):].strip())
        return matches[-1] if matches else None


def _validate_agent(agent: str) -> str:
    if agent not in AGENTS:
        raise ValueError("agent must be AGENT-01 or AGENT-02")
    return agent


def publish_key(issue: int, agent: str, public_key_file: str) -> None:
    agent = _validate_agent(agent)
    comments = IssueComments(issue)
    key = Path(public_key_file).read_bytes()
    if b"BEGIN PUBLIC KEY" not in key or len(key) > 16_384:
        raise ValueError("invalid public key PEM")
    encoded = base64.b64encode(key).decode("ascii")
    comments.post(f"{KEY_MARKER}|{comments.run_id}|{agent}|{encoded}")
    print(json.dumps({"event": "BBS_AGENT_PUBLIC_KEY_PUBLISHED", "agent": agent}))


def wait_keys(issue: int, agents: list[str], output_dir: str, timeout: int) -> None:
    expected = {_validate_agent(agent) for agent in agents}
    if not expected or timeout < 1 or timeout > 900:
        raise ValueError("invalid agents or timeout")
    comments = IssueComments(issue)
    deadline = time.monotonic() + timeout
    found: dict[str, bytes] = {}
    while time.monotonic() < deadline:
        for agent in expected - found.keys():
            encoded = comments.find(KEY_MARKER, agent)
            if not encoded:
                continue
            try:
                key = base64.b64decode(encoded, validate=True)
            except ValueError as exc:
                raise RuntimeError(f"invalid encoded public key for {agent}") from exc
            if b"BEGIN PUBLIC KEY" not in key or len(key) > 16_384:
                raise RuntimeError(f"invalid public key for {agent}")
            found[agent] = key
        if found.keys() >= expected:
            break
        time.sleep(2)
    if found.keys() < expected:
        raise TimeoutError("timed out waiting for agent public keys")
    dest = Path(output_dir)
    dest.mkdir(parents=True, exist_ok=True)
    for agent, key in found.items():
        path = dest / f"{agent}.pub.pem"
        path.write_bytes(key)
        path.chmod(0o600)
    print(json.dumps({"event": "BBS_AGENT_PUBLIC_KEYS_READY", "agents": sorted(found)}))


def encrypt_token(issue: int, agent: str, token_file: str, public_key_file: str, output_file: str | None = None) -> None:
    agent = _validate_agent(agent)
    token = Path(token_file).read_bytes().strip()
    if not token or len(token) > 512:
        raise ValueError("invalid token file")
    comments = IssueComments(issue)
    with tempfile.TemporaryDirectory(prefix="mf-token-") as temp:
        input_path = Path(temp) / "token"
        output_path = Path(temp) / "ciphertext"
        input_path.write_bytes(token)
        subprocess.run(
            [
                "openssl", "pkeyutl", "-encrypt", "-pubin",
                "-inkey", str(Path(public_key_file).resolve()),
                "-in", str(input_path), "-out", str(output_path),
                "-pkeyopt", "rsa_padding_mode:oaep",
                "-pkeyopt", "rsa_oaep_md:sha256",
            ],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
        )
        ciphertext = output_path.read_bytes()
        encoded = base64.b64encode(ciphertext).decode("ascii")
    if output_file:
        destination = Path(output_file)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(ciphertext)
        destination.chmod(0o600)
    comments.post(f"{TOKEN_MARKER}|{comments.run_id}|{agent}|{encoded}")
    print(json.dumps({"event": "BBS_AGENT_TOKEN_ENCRYPTED_AND_PUBLISHED", "agent": agent}))


def wait_token(issue: int, agent: str, output_file: str, timeout: int) -> None:
    agent = _validate_agent(agent)
    if timeout < 1 or timeout > 900:
        raise ValueError("timeout must be 1..900 seconds")
    comments = IssueComments(issue)
    deadline = time.monotonic() + timeout
    encoded = None
    while time.monotonic() < deadline:
        encoded = comments.find(TOKEN_MARKER, agent)
        if encoded:
            break
        time.sleep(2)
    if not encoded:
        raise TimeoutError(f"timed out waiting for encrypted token for {agent}")
    try:
        ciphertext = base64.b64decode(encoded, validate=True)
    except ValueError as exc:
        raise RuntimeError("invalid encrypted token encoding") from exc
    if not ciphertext or len(ciphertext) > 16_384:
        raise RuntimeError("encrypted token payload size invalid")
    path = Path(output_file)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(ciphertext)
    path.chmod(0o600)
    print(json.dumps({"event": "BBS_AGENT_ENCRYPTED_TOKEN_RECEIVED", "agent": agent}))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("publish-key")
    p.add_argument("--issue", type=int, required=True)
    p.add_argument("--agent", required=True)
    p.add_argument("--public-key", required=True)
    p = sub.add_parser("wait-keys")
    p.add_argument("--issue", type=int, required=True)
    p.add_argument("--agents", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--timeout", type=int, default=300)
    p = sub.add_parser("publish-token")
    p.add_argument("--issue", type=int, required=True)
    p.add_argument("--agent", required=True)
    p.add_argument("--token-file", required=True)
    p.add_argument("--public-key", required=True)
    p.add_argument("--output-file")
    p = sub.add_parser("wait-token")
    p.add_argument("--issue", type=int, required=True)
    p.add_argument("--agent", required=True)
    p.add_argument("--output-file", required=True)
    p.add_argument("--timeout", type=int, default=300)
    args = parser.parse_args()

    if args.cmd == "publish-key":
        publish_key(args.issue, args.agent, args.public_key)
    elif args.cmd == "wait-keys":
        wait_keys(args.issue, args.agents.split(","), args.output_dir, args.timeout)
    elif args.cmd == "publish-token":
        encrypt_token(args.issue, args.agent, args.token_file, args.public_key, args.output_file)
    elif args.cmd == "wait-token":
        wait_token(args.issue, args.agent, args.output_file, args.timeout)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

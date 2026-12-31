#!/usr/bin/env python3
"""Ephemeral authenticated HTTP echo endpoint for MatrixFlow runner tests."""
import argparse
import hashlib
import json
import os
import platform
import queue
import re
import subprocess
import struct
import tempfile
import threading
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from lattice_batch import compute_batch

REPO = "pirateal/MatrixFlow"
ISSUE = 526
MAX_BYTES = 1024 * 1024


def api(method, url, token, data=None):
    raw = None if data is None else json.dumps(data).encode()
    req = urllib.request.Request(
        url,
        data=raw,
        method=method,
        headers={
            "Accept": "application/vnd.github+json",
            "Authorization": "Bearer " + token,
            "X-GitHub-Api-Version": "2022-11-28",
            "Content-Type": "application/json",
            "User-Agent": "MatrixFlow-DataPlane-Probe",
        },
    )
    with urllib.request.urlopen(req, timeout=20) as response:
        body = response.read()
        return json.loads(body) if body else {}


def verify_payload(data, expected):
    return len(data) <= MAX_BYTES and hashlib.sha256(data).hexdigest() == expected


def valid_oidc_claims(claims, run_id):
    expected_workflow = (
        REPO
        + "/.github/workflows/matrixflow-quick-tunnel-dataplane.yml"
        + "@refs/heads/matrixflow-quick-tunnel-dataplane"
    )
    return (
        claims.get("repository") == REPO
        and claims.get("workflow_ref") == expected_workflow
        and str(claims.get("run_id")) == str(run_id)
    )



def cached_token_is_valid(expires_at, now=None):
    """A cached OIDC token remains trusted only until its signed exp claim."""
    current_time = time.time() if now is None else now
    return float(expires_at) > current_time



def client_job_state(jobs):
    """Return the ARM64 client job status from a workflow jobs response."""
    for job in jobs:
        if job.get("name") == "HTTPS relay client / Ubuntu ARM64":
            return job.get("status"), job.get("conclusion")
    return None


def wait_for_client_job(token, run_id, timeout_seconds=180):
    """Keep the relay alive only until the matching ARM64 job completes."""
    url = (
        "https://api.github.com/repos/"
        + REPO
        + "/actions/runs/"
        + str(run_id)
        + "/jobs?per_page=100"
    )
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        payload = api("GET", url, token)
        state = client_job_state(payload.get("jobs", []))
        if state and state[0] == "completed":
            if state[1] != "success":
                raise RuntimeError("ARM64 client job completed with " + str(state[1]))
            print("ARM64 client job completed; stopping relay", flush=True)
            return
        time.sleep(min(3.0, max(0.1, deadline - time.monotonic())))
    raise TimeoutError("ARM64 client job did not complete before relay timeout")


def download_cloudflared(token):
    arch = (
        "arm64"
        if platform.machine().lower() in ("aarch64", "arm64")
        else "amd64"
    )
    req = urllib.request.Request(
        "https://api.github.com/repos/cloudflare/cloudflared/releases/latest",
        headers={
            "Accept": "application/vnd.github+json",
            "Authorization": "Bearer " + token,
            "User-Agent": "MatrixFlow-DataPlane-Probe",
        },
    )
    with urllib.request.urlopen(req, timeout=30) as response:
        release = json.loads(response.read())
    name = "cloudflared-linux-" + arch
    asset = next((a for a in release["assets"] if a["name"] == name), None)
    if not asset:
        raise RuntimeError("No cloudflared asset for " + arch)
    target = Path(tempfile.gettempdir()) / name
    urllib.request.urlretrieve(asset["browser_download_url"], target)
    target.chmod(0o755)
    return str(target), release.get("tag_name", "unknown")


class EchoHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_POST(self):
        if self.path not in ("/echo", "/lattice"):
            self.send_error(404)
            return
        auth = self.headers.get("Authorization", "")
        if not auth.startswith("Bearer ") or not self.server.validate_token(
            auth[7:].strip()
        ):
            self.send_error(403)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self.send_error(400)
            return
        if length < 1 or length > MAX_BYTES:
            self.send_error(413)
            return
        payload = self.rfile.read(length)
        if not verify_payload(payload, self.headers.get("X-MatrixFlow-SHA256", "")):
            self.send_error(422, "payload digest mismatch")
            return
        if self.path == "/echo":
            response_payload = payload
        else:
            try:
                response_payload = compute_batch(payload)
            except (ValueError, struct.error) as exc:
                self.send_error(422, str(exc)[:180])
                return
        response_digest = hashlib.sha256(response_payload).hexdigest()
        self.send_response(200)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Length", str(len(response_payload)))
        self.send_header("X-MatrixFlow-SHA256", response_digest)
        self.end_headers()
        self.wfile.write(response_payload)

    def log_message(self, fmt, *args):
        print("http " + (fmt % args), flush=True)


class EchoServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address, handler, run_id):
        super().__init__(address, handler)
        self.run_id = str(run_id)
        self.valid_tokens = {}
        self._token_lock = threading.Lock()
        self.jwks = None

    def validate_token(self, token):
        fingerprint = hashlib.sha256(token.encode()).hexdigest()
        with self._token_lock:
            cached_expiry = self.valid_tokens.get(fingerprint)
            if cached_expiry is not None:
                if cached_token_is_valid(cached_expiry):
                    return True
                del self.valid_tokens[fingerprint]

            try:
                import jwt

                if self.jwks is None:
                    self.jwks = jwt.PyJWKClient(
                        "https://token.actions.githubusercontent.com/.well-known/jwks"
                    )
                signing_key = self.jwks.get_signing_key_from_jwt(token)
                claims = jwt.decode(
                    token,
                    signing_key.key,
                    algorithms=["RS256"],
                    audience="matrixflow-mhrf-dataplane",
                    issuer="https://token.actions.githubusercontent.com",
                    options={"require": ["exp", "iat", "iss", "aud", "sub"]},
                )
                if not valid_oidc_claims(claims, self.run_id):
                    return False
                expires_at = claims["exp"]
                if not cached_token_is_valid(expires_at):
                    return False
                self.valid_tokens[fingerprint] = expires_at
                return True
            except Exception as exc:
                print("OIDC validation failed: " + str(exc)[:180], flush=True)
                return False


def _pipe_reader(stream, output):
    """Drain cloudflared output without blocking the tunnel-startup deadline."""
    try:
        for line in stream:
            output.put(line)
    finally:
        output.put(None)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--duration-seconds", type=int, default=300)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    token = os.environ["GITHUB_TOKEN"]
    run_id = os.environ["GITHUB_RUN_ID"]
    server = EchoServer(("127.0.0.1", args.port), EchoHandler, run_id)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    tunnel = None
    comment_id = None
    try:
        binary, version = download_cloudflared(token)
        tunnel = subprocess.Popen(
            [
                binary,
                "tunnel",
                "--url",
                "http://127.0.0.1:" + str(args.port),
                "--no-autoupdate",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        tunnel_lines = queue.Queue()
        threading.Thread(
            target=_pipe_reader,
            args=(tunnel.stdout, tunnel_lines),
            daemon=True,
        ).start()

        endpoint = None
        deadline = time.monotonic() + 150
        while time.monotonic() < deadline and tunnel.poll() is None:
            try:
                line = tunnel_lines.get(timeout=0.5)
            except queue.Empty:
                continue
            if line is None:
                break
            print("cloudflared: " + line.rstrip()[-300:], flush=True)
            match = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", line)
            if match:
                endpoint = match.group(0)
                break
        if not endpoint:
            raise RuntimeError("Quick Tunnel URL not announced before startup deadline")

        state = {
            "run_id": run_id,
            "status": "online",
            "endpoint": endpoint,
            "transport": "Cloudflare Quick Tunnel HTTPS ingress",
            "cloudflared_version": version,
            "published_utc": datetime.now(timezone.utc).isoformat(),
        }
        body = "<!-- MHRF_TUNNEL run=" + run_id + " -->\n" + json.dumps(
            state, sort_keys=True
        )
        created = api(
            "POST",
            "https://api.github.com/repos/"
            + REPO
            + "/issues/"
            + str(ISSUE)
            + "/comments",
            token,
            {"body": body},
        )
        comment_id = created["id"]
        print(json.dumps({"event": "tunnel_online", **state}), flush=True)
        wait_for_client_job(token, run_id, timeout_seconds=args.duration_seconds)
    finally:
        if comment_id:
            try:
                state = {
                    "run_id": run_id,
                    "status": "finished",
                    "published_utc": datetime.now(timezone.utc).isoformat(),
                }
                body = "<!-- MHRF_TUNNEL run=" + run_id + " -->\n" + json.dumps(
                    state, sort_keys=True
                )
                api(
                    "PATCH",
                    "https://api.github.com/repos/"
                    + REPO
                    + "/issues/comments/"
                    + str(comment_id),
                    token,
                    {"body": body},
                )
            except Exception as exc:
                print("shutdown publish failed: " + str(exc)[:180], flush=True)
        if tunnel and tunnel.poll() is None:
            tunnel.terminate()
            try:
                tunnel.wait(timeout=10)
            except subprocess.TimeoutExpired:
                tunnel.kill()
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Serve RSA-encrypted, per-agent BBS credentials only over the private TUN overlay."""
from __future__ import annotations

import argparse
import ipaddress
import json
import os
import tempfile
import time
import urllib.error
import urllib.request
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

AGENTS = {"AGENT-01", "AGENT-02"}
OVERLAY_NETWORK = ipaddress.ip_network("10.239.0.0/24")
CIPHERTEXT_BYTES = 256


def emit_event(event: str, peer: str, endpoint: str, status: int) -> None:
    """Emit safe relay diagnostics; never include payloads, headers, or credentials."""
    print(json.dumps({
        "event": event,
        "peer": peer,
        "endpoint": endpoint,
        "status": status,
    }, sort_keys=True), flush=True)


def validate_agent(agent: str) -> str:
    if agent not in AGENTS:
        raise ValueError("agent must be AGENT-01 or AGENT-02")
    return agent


class TokenRelayHandler(BaseHTTPRequestHandler):
    server_version = "MatrixFlowEncryptedTokenRelay/1"

    def __init__(self, *args, directory: Path, **kwargs):
        self.directory = directory
        super().__init__(*args, **kwargs)

    def _peer_allowed(self) -> bool:
        try:
            address = ipaddress.ip_address(self.client_address[0])
        except ValueError:
            return False
        return address.is_loopback or address in OVERLAY_NETWORK

    def _send(self, status: int, body: bytes, content_type: str = "text/plain") -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        peer = str(self.client_address[0])
        if not self._peer_allowed():
            self._send(403, b"private overlay peers only\n")
            emit_event("TOKEN_RELAY_REQUEST", peer, "denied", 403)
            return
        path = urlsplit(self.path).path
        if path == "/health":
            self._send(200, b"ready\n")
            emit_event("TOKEN_RELAY_REQUEST", peer, "/health", 200)
            return
        prefix = "/v1/tokens/"
        if not path.startswith(prefix):
            self._send(404, b"not found\n")
            emit_event("TOKEN_RELAY_REQUEST", peer, "unknown", 404)
            return
        agent = path[len(prefix):]
        if agent not in AGENTS or "/" in agent:
            self._send(404, b"not found\n")
            emit_event("TOKEN_RELAY_REQUEST", peer, "unknown-agent", 404)
            return
        endpoint = "/v1/tokens/" + agent
        token_path = self.directory / (agent + ".enc")
        try:
            ciphertext = token_path.read_bytes()
        except OSError:
            self._send(404, b"encrypted token not ready\n")
            emit_event("TOKEN_RELAY_REQUEST", peer, endpoint, 404)
            return
        if len(ciphertext) != CIPHERTEXT_BYTES:
            self._send(503, b"encrypted token has invalid size\n")
            emit_event("TOKEN_RELAY_REQUEST", peer, endpoint, 503)
            return
        self._send(200, ciphertext, "application/octet-stream")
        emit_event("TOKEN_RELAY_REQUEST", peer, endpoint, 200)

    def log_message(self, fmt: str, *args) -> None:
        # Do not log request headers or credential material.
        return


def create_server(bind: str, port: int, directory: str | Path) -> ThreadingHTTPServer:
    root = Path(directory).resolve()
    if not root.is_dir():
        raise ValueError("token relay directory must exist")
    handler = partial(TokenRelayHandler, directory=root)
    return ThreadingHTTPServer((bind, port), handler)


def fetch_token(base_url: str, agent: str, output_file: str | Path,
                timeout: int = 300) -> Path:
    agent = validate_agent(agent)
    if timeout < 1 or timeout > 900:
        raise ValueError("timeout must be 1..900 seconds")
    url = base_url.rstrip("/") + "/v1/tokens/" + agent
    request = urllib.request.Request(
        url,
        headers={"Accept": "application/octet-stream",
                 "User-Agent": "MatrixFlow-private-overlay-agent"},
    )
    deadline = time.monotonic() + timeout
    last_error: Exception | None = None
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(request, timeout=min(10, timeout)) as response:
                ciphertext = response.read(CIPHERTEXT_BYTES + 1)
                if len(ciphertext) != CIPHERTEXT_BYTES:
                    raise RuntimeError("encrypted token payload must be exactly 256 bytes")
            destination = Path(output_file)
            destination.parent.mkdir(parents=True, exist_ok=True)
            fd, temporary = tempfile.mkstemp(prefix=destination.name + ".", dir=destination.parent)
            try:
                with os.fdopen(fd, "wb") as stream:
                    stream.write(ciphertext)
                os.chmod(temporary, 0o600)
                os.replace(temporary, destination)
            finally:
                if os.path.exists(temporary):
                    os.unlink(temporary)
            return destination
        except urllib.error.HTTPError as exc:
            if exc.code not in (404, 503):
                raise RuntimeError(f"encrypted token relay HTTP {exc.code}") from exc
            last_error = exc
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
            last_error = exc
        time.sleep(min(1.0, max(0.0, deadline - time.monotonic())))
    raise TimeoutError(f"encrypted token relay unavailable for {agent}: {last_error}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    serve = sub.add_parser("serve")
    serve.add_argument("--bind", default="10.239.0.11")
    serve.add_argument("--port", type=int, default=8788)
    serve.add_argument("--directory", required=True)
    fetch = sub.add_parser("fetch")
    fetch.add_argument("--url", required=True)
    fetch.add_argument("--agent", required=True)
    fetch.add_argument("--output-file", required=True)
    fetch.add_argument("--timeout", type=int, default=300)
    args = parser.parse_args()

    if args.command == "serve":
        server = create_server(args.bind, args.port, args.directory)
        print(f"ENCRYPTED_TOKEN_RELAY_LISTENING bind={args.bind} port={args.port}", flush=True)
        try:
            server.serve_forever(poll_interval=0.5)
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
    else:
        path = fetch_token(args.url, args.agent, args.output_file, args.timeout)
        print(f"ENCRYPTED_TOKEN_RELAY_FETCHED agent={args.agent} bytes={path.stat().st_size}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

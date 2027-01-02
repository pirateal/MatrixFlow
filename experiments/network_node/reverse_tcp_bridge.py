#!/usr/bin/env python3
"""Authenticated controller-routed TCP streams over outbound WebSocket/TLS links.

The WebSocket is only the reachable ingress. MatrixFlow authenticates each
worker with a per-run HMAC token, then tcp_mux carries independent byte streams.
Routes are worker-ID + named-service allowlisted; no arbitrary host/port or shell.
"""
import argparse
import base64
import hashlib
import hmac
import json
import ipaddress
import os
import secrets
import socket
import socketserver
import ssl
import struct
import threading
import time
from datetime import datetime, timedelta
from email.utils import parsedate_to_datetime
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from tcp_mux import MuxTunnel
from secure_tls_stream import TLSByteStream, certificate_sha256
from virtual_port_map import VirtualPortRegistry
from routed_device import MatrixFlowRoutedDevice

MAX_HTTP_HEADER = 8192
MAX_WS_MESSAGE = 128 * 1024
RENDEZVOUS_MARKER = "<!-- MF-REVERSE-TCP-BRIDGE-1 -->"
API = "https://api.github.com"


def recv_exact(sock, size):
    chunks = []
    while size:
        part = sock.recv(size)
        if not part:
            raise ConnectionError("peer closed")
        chunks.append(part)
        size -= len(part)
    return b"".join(chunks)


def send_frame(sock, obj):
    raw = json.dumps(obj, separators=(",", ":")).encode("utf-8")
    if not raw or len(raw) > 1 << 20:
        raise ValueError("control frame too large")
    sock.sendall(struct.pack("!I", len(raw)) + raw)


def recv_frame(sock):
    size = struct.unpack("!I", recv_exact(sock, 4))[0]
    if size < 2 or size > 1 << 20:
        raise ValueError("invalid control frame size")
    return json.loads(recv_exact(sock, size))


def token_proof(token, nonce, node_id, run_id):
    message = f"{nonce}:{node_id}:{run_id}".encode()
    return hmac.new(token.encode(), message, hashlib.sha256).hexdigest()


def _read_http_header(sock):
    raw = bytearray()
    while not raw.endswith(b"\r\n\r\n"):
        if len(raw) >= MAX_HTTP_HEADER:
            raise ValueError("WebSocket HTTP header too large")
        part = sock.recv(1)
        if not part:
            raise ConnectionError("closed during WebSocket handshake")
        raw.extend(part)
    return bytes(raw)


def _parse_headers(raw):
    lines = raw.decode("latin-1").split("\r\n")
    first = lines[0]
    headers = {}
    for line in lines[1:]:
        if not line or ":" not in line:
            continue
        name, value = line.split(":", 1)
        headers[name.strip().lower()] = value.strip()
    return first, headers


def accept_websocket(sock):
    first, headers = _parse_headers(_read_http_header(sock))
    if not first.startswith("GET /mfrpc "):
        raise PermissionError("only /mfrpc WebSocket endpoint is allowed")
    if headers.get("upgrade", "").lower() != "websocket":
        raise ValueError("missing WebSocket upgrade")
    if "upgrade" not in headers.get("connection", "").lower():
        raise ValueError("invalid WebSocket Connection header")
    if headers.get("sec-websocket-version") != "13":
        raise ValueError("unsupported WebSocket version")
    key = headers.get("sec-websocket-key", "")
    try:
        decoded = base64.b64decode(key, validate=True)
    except Exception as exc:
        raise ValueError("invalid WebSocket key") from exc
    if len(decoded) != 16:
        raise ValueError("invalid WebSocket key length")
    accept = base64.b64encode(hashlib.sha1(
        (key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode()
    ).digest()).decode()
    response = (
        "HTTP/1.1 101 Switching Protocols\r\n"
        "Upgrade: websocket\r\n"
        "Connection: Upgrade\r\n"
        "Sec-WebSocket-Accept: " + accept + "\r\n\r\n"
    )
    sock.sendall(response.encode("ascii"))
    return WSByteStream(sock, client=False)


class WSByteStream:
    """Socket-like byte stream adapter over WebSocket binary messages."""

    def __init__(self, sock, client):
        self.sock = sock
        self.client = client
        self._send_lock = threading.Lock()
        self._recv_lock = threading.Lock()
        self._buffer = bytearray()
        self._fragment = bytearray()
        self._fragment_active = False
        self._eof = False
        self._closed = False

    def _send_ws_frame(self, payload, opcode=2):
        if len(payload) > MAX_WS_MESSAGE:
            raise ValueError("WebSocket message exceeds limit")
        first = 0x80 | opcode
        mask_bit = 0x80 if self.client else 0
        length = len(payload)
        if length < 126:
            header = bytes((first, mask_bit | length))
        elif length <= 65535:
            header = bytes((first, mask_bit | 126)) + struct.pack("!H", length)
        else:
            header = bytes((first, mask_bit | 127)) + struct.pack("!Q", length)
        if self.client:
            mask = secrets.token_bytes(4)
            encoded = bytes(value ^ mask[i & 3] for i, value in enumerate(payload))
            packet = header + mask + encoded
        else:
            packet = header + payload
        with self._send_lock:
            if self._closed:
                raise ConnectionError("WebSocket is closed")
            self.sock.sendall(packet)

    def sendall(self, data):
        self._send_ws_frame(bytes(data), opcode=2)

    def _read_ws_message(self):
        while True:
            first, second = recv_exact(self.sock, 2)
            fin = bool(first & 0x80)
            if first & 0x70:
                raise ValueError("WebSocket extensions are not negotiated")
            opcode = first & 0x0F
            masked = bool(second & 0x80)
            if masked == self.client:
                raise ValueError("invalid WebSocket masking direction")
            length = second & 0x7F
            if length == 126:
                length = struct.unpack("!H", recv_exact(self.sock, 2))[0]
            elif length == 127:
                length = struct.unpack("!Q", recv_exact(self.sock, 8))[0]
            if length > MAX_WS_MESSAGE:
                raise ValueError("WebSocket frame exceeds limit")
            if opcode >= 8 and (not fin or length > 125):
                raise ValueError("invalid WebSocket control frame")
            mask = recv_exact(self.sock, 4) if masked else b""
            payload = recv_exact(self.sock, length) if length else b""
            if masked:
                payload = bytes(value ^ mask[i & 3] for i, value in enumerate(payload))

            if opcode == 9:  # ping
                self._send_ws_frame(payload, opcode=10)
                continue
            if opcode == 10:  # pong
                continue
            if opcode == 8:  # close
                try:
                    self._send_ws_frame(payload[:125], opcode=8)
                except OSError:
                    pass
                self._eof = True
                return b""
            if opcode == 2:
                if self._fragment_active:
                    raise ValueError("nested WebSocket data frame")
                if fin:
                    return payload
                self._fragment = bytearray(payload)
                self._fragment_active = True
                continue
            if opcode == 0 and self._fragment_active:
                self._fragment.extend(payload)
                if len(self._fragment) > MAX_WS_MESSAGE:
                    raise ValueError("fragmented WebSocket message too large")
                if fin:
                    result = bytes(self._fragment)
                    self._fragment.clear()
                    self._fragment_active = False
                    return result
                continue
            raise ValueError("unsupported WebSocket opcode")

    def recv(self, size):
        if size <= 0:
            return b""
        with self._recv_lock:
            while not self._buffer and not self._eof:
                message = self._read_ws_message()
                if message:
                    self._buffer.extend(message)
            if not self._buffer:
                return b""
            result = bytes(self._buffer[:size])
            del self._buffer[:size]
            return result

    def shutdown(self, how):
        try:
            self.sock.shutdown(how)
        except OSError:
            pass

    def close(self):
        if self._closed:
            return
        self._closed = True
        try:
            self.sock.close()
        except OSError:
            pass


def resolve_doh(hostname, timeout=5):
    """Resolve a late-propagating temporary ingress name through public DoH."""
    query = urllib.parse.urlencode({"name": hostname, "type": "A"})
    resolvers = (
        "https://cloudflare-dns.com/dns-query?" + query,
        "https://dns.google/resolve?" + query,
    )
    for url in resolvers:
        try:
            request = urllib.request.Request(
                url, headers={"Accept": "application/dns-json",
                              "User-Agent": "MatrixFlow-DNS-Fallback/1"}
            )
            with urllib.request.urlopen(request, timeout=min(timeout, 6)) as response:
                payload = json.loads(response.read().decode("utf-8"))
            if payload.get("Status") != 0:
                continue
            addresses = []
            for item in payload.get("Answer", []):
                if item.get("type") not in (1, 28):
                    continue
                value = item.get("data", "").strip()
                try:
                    ipaddress.ip_address(value)
                except ValueError:
                    continue
                if value not in addresses:
                    addresses.append(value)
            if addresses:
                return addresses
        except (OSError, ValueError, urllib.error.URLError):
            continue
    return []


def connect_websocket(url, timeout=20):
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme not in ("ws", "wss") or not parsed.hostname:
        raise ValueError("rendezvous URL must be ws:// or wss://")
    if parsed.path not in ("", "/", "/mfrpc"):
        raise ValueError("unexpected WebSocket path")
    port = parsed.port or (443 if parsed.scheme == "wss" else 80)
    try:
        raw = socket.create_connection((parsed.hostname, port), timeout=timeout)
    except socket.gaierror as system_dns_error:
        addresses = resolve_doh(parsed.hostname, timeout=timeout)
        if not addresses:
            raise system_dns_error
        raw = None
        last_error = system_dns_error
        for address in addresses:
            try:
                raw = socket.create_connection((address, port), timeout=timeout)
                print(json.dumps({"event": "doh_dns_fallback", "host": parsed.hostname,
                                  "address_family": "IPv6" if ":" in address else "IPv4"}),
                      flush=True)
                break
            except OSError as exc:
                last_error = exc
        if raw is None:
            raise last_error
    if parsed.scheme == "wss":
        context = ssl.create_default_context()
        sock = context.wrap_socket(raw, server_hostname=parsed.hostname)
    else:
        sock = raw
    sock.settimeout(timeout)
    key = base64.b64encode(secrets.token_bytes(16)).decode()
    path = "/mfrpc"
    if parsed.query:
        path += "?" + parsed.query
    request = (
        "GET " + path + " HTTP/1.1\r\n"
        "Host: " + parsed.netloc + "\r\n"
        "Upgrade: websocket\r\n"
        "Connection: Upgrade\r\n"
        "Sec-WebSocket-Key: " + key + "\r\n"
        "Sec-WebSocket-Version: 13\r\n"
        "User-Agent: MatrixFlow-Reverse-TCP-Bridge/1\r\n\r\n"
    )
    sock.sendall(request.encode("ascii"))
    first, headers = _parse_headers(_read_http_header(sock))
    expected = base64.b64encode(hashlib.sha1(
        (key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode()
    ).digest()).decode()
    if " 101 " not in first or headers.get("sec-websocket-accept") != expected:
        raise ConnectionError("WebSocket upgrade rejected: " + first)
    sock.settimeout(None)
    return WSByteStream(sock, client=True)


def connect_websocket_retry(url, timeout=45):
    deadline = time.monotonic() + timeout
    last_error = None
    attempt = 0
    while time.monotonic() < deadline:
        attempt += 1
        try:
            return connect_websocket(url, timeout=min(12, max(2, deadline - time.monotonic())))
        except (OSError, ssl.SSLError, ConnectionError, TimeoutError) as exc:
            last_error = exc
            print(json.dumps({"event": "websocket_retry", "attempt": attempt,
                              "error": type(exc).__name__}), flush=True)
            time.sleep(min(3, max(0.5, deadline - time.monotonic())))
    raise TimeoutError("WebSocket ingress did not become reachable: " + str(last_error))


class GitHubAPIError(RuntimeError):
    """Sanitized GitHub REST failure; never contains request credentials."""

    def __init__(self, details, *, retryable=False, retry_after_seconds=None):
        super().__init__(json.dumps(details, sort_keys=True))
        self.details = details
        self.retryable = bool(retryable)
        self.retry_after_seconds = retry_after_seconds


def _github_http_error(exc, method, url):
    try:
        raw_body = exc.read(4096)
    except OSError:
        raw_body = b""
    try:
        payload = json.loads(raw_body.decode("utf-8")) if raw_body else {}
    except (UnicodeDecodeError, ValueError):
        payload = {}
    message = payload.get("message") if isinstance(payload, dict) else None
    if not isinstance(message, str):
        message = raw_body.decode("utf-8", errors="replace").strip()[:500]
    headers = exc.headers
    retry_after = None
    raw_retry_after = headers.get("Retry-After") if headers else None
    if raw_retry_after:
        try:
            retry_after = max(0.0, float(raw_retry_after))
        except (TypeError, ValueError):
            try:
                retry_after = max(
                    0.0,
                    (parsedate_to_datetime(raw_retry_after).timestamp() - time.time()),
                )
            except (TypeError, ValueError, OverflowError):
                retry_after = None
    remaining = headers.get("X-RateLimit-Remaining") if headers else None
    reset = headers.get("X-RateLimit-Reset") if headers else None
    if retry_after is None and remaining == "0" and reset:
        try:
            retry_after = max(0.0, float(reset) - time.time())
        except (TypeError, ValueError):
            pass
    lowered = message.lower()
    retryable = exc.code == 429 or (
        exc.code == 403 and (
            retry_after is not None or remaining == "0" or
            "secondary rate limit" in lowered or
            "abuse detection" in lowered or
            "rate limit exceeded" in lowered
        )
    )
    parsed = urllib.parse.urlsplit(url)
    details = {
        "status": exc.code,
        "method": method.upper(),
        "path": parsed.path,
        "message": message[:500],
        "documentation_url": (
            payload.get("documentation_url")
            if isinstance(payload, dict) else None
        ),
        "request_id": headers.get("X-GitHub-Request-Id") if headers else None,
        "rate_limit_resource": headers.get("X-RateLimit-Resource") if headers else None,
        "rate_limit_remaining": remaining,
        "rate_limit_reset": reset,
        "retry_after_seconds": retry_after,
    }
    return GitHubAPIError(
        details, retryable=retryable, retry_after_seconds=retry_after
    )


def github_api(method, url, token, payload=None):
    body = None if payload is None else json.dumps(payload).encode()
    request = urllib.request.Request(url, data=body, method=method, headers={
        "Accept": "application/vnd.github+json",
        "Authorization": "Bearer " + token,
        "X-GitHub-Api-Version": "2022-11-28",
        "Content-Type": "application/json",
        "User-Agent": "MatrixFlow-Reverse-TCP-Bridge",
    })
    parsed = urllib.parse.urlsplit(url)
    max_rate_retries = 3 if method.upper() == "GET" else 0
    retry_index = 0
    while True:
        try:
            with urllib.request.urlopen(request, timeout=20) as response:
                content = response.read()
                return json.loads(content) if content else {}
        except urllib.error.HTTPError as exc:
            error = _github_http_error(exc, method, url)
            print(json.dumps({
                "event": "github_api_error",
                **error.details,
            }, sort_keys=True), flush=True)
            if not error.retryable or retry_index >= max_rate_retries:
                raise error from exc
            delay = error.retry_after_seconds
            if delay is None:
                delay = min(2 ** retry_index, 30)
            # Do not sleep indefinitely inside a worker. Report the server's
            # requested delay so the caller can fail clearly and retry later.
            if delay > 90:
                raise error from exc
            retry_index += 1
            print(json.dumps({
                "event": "github_api_retry",
                "method": method.upper(),
                "path": parsed.path,
                "attempt": retry_index,
                "delay_seconds": delay,
            }, sort_keys=True), flush=True)
            time.sleep(delay)


def verify_worker_github_token(token, repo, run_id, worker_id, branch, head_sha):
    if not isinstance(token, str) or len(token) < 30:
        raise PermissionError("missing short-lived GitHub Actions token")
    run_url = f"{API}/repos/{repo}/actions/runs/{run_id}"
    run = github_api("GET", run_url, token)
    if str(run.get("id")) != str(run_id):
        raise PermissionError("GitHub token cannot verify this Actions run")
    if (run.get("repository") or {}).get("full_name") != repo:
        raise PermissionError("GitHub token belongs to another repository")
    if run.get("head_branch") != branch or run.get("head_sha") != head_sha:
        raise PermissionError("GitHub Actions run ref does not match this controller")
    jobs_url = f"{API}/repos/{repo}/actions/runs/{run_id}/jobs?per_page=100"
    jobs = github_api("GET", jobs_url, token).get("jobs", [])
    prefix = f"workers ({worker_id}, "
    if not any(job.get("name", "").startswith(prefix) and
               job.get("status") == "in_progress" for job in jobs):
        raise PermissionError("no active authorized worker job matches this identity")


def publish_rendezvous(public_url, github_token, repo, run_id, issue,
                       workers, ttl, branch, head_sha, tls_fingerprint=None,
                       generation=1, epoch=None):
    record = {
        "run_id": str(run_id), "repo": repo, "branch": branch,
        "head_sha": head_sha, "url": public_url,
        "workers": sorted(workers), "expires": int(time.time() + ttl),
    }
    if type(generation) is not int or generation < 1:
        raise ValueError("rendezvous generation must be a positive integer")
    # Legacy reverse-TCP workflows do not yet participate in the overlay
    # generation handshake. Give their rendezvous record a unique epoch while
    # preserving strict validation whenever a caller supplies one.
    if epoch is None:
        epoch = secrets.token_hex(16)
    if not isinstance(epoch, str) or len(epoch) != 32:
        raise ValueError("rendezvous epoch must be 128-bit hex text")
    try:
        bytes.fromhex(epoch)
    except ValueError as exc:
        raise ValueError("rendezvous epoch must be hexadecimal") from exc
    record["generation"] = generation
    record["epoch"] = epoch.lower()
    if tls_fingerprint is not None:
        if (not isinstance(tls_fingerprint, str) or len(tls_fingerprint) != 64
                or any(ch not in "0123456789abcdef" for ch in tls_fingerprint)):
            raise ValueError("TLS fingerprint must be lowercase SHA-256 hex")
        record["tls_fingerprint"] = tls_fingerprint
    body = RENDEZVOUS_MARKER + "\n" + json.dumps({"record": record}, separators=(",", ":"))
    url = f"{API}/repos/{repo}/issues/{issue}/comments"
    github_api("POST", url, github_token, {"body": body})
    print(json.dumps({"event": "rendezvous_published", "url": public_url,
                      "workers": sorted(workers), "expires": record["expires"]}), flush=True)


def find_rendezvous(github_token, repo, run_id, issue, timeout,
                    require_tls=False, return_record=False,
                    require_generation=False, allow_plain_ws=False):
    if allow_plain_ws and not require_tls:
        raise ValueError("plain WebSocket transport is permitted only with pinned inner TLS")
    # The issue has accumulated many unrelated MatrixFlow runner reports.
    # Do not rely on comment sort order: query only comments updated since
    # this Actions run began, otherwise page one can contain only old records.
    run_url = f"{API}/repos/{repo}/actions/runs/{run_id}"
    run = github_api("GET", run_url, github_token)
    created = run.get("created_at")
    if not created:
        raise RuntimeError("GitHub Actions run response omitted created_at")
    run_started = datetime.fromisoformat(
        created.replace("Z", "+00:00")
    ) - timedelta(minutes=2)
    since = run_started.isoformat(timespec="seconds").replace("+00:00", "Z")
    query = urllib.parse.urlencode({"per_page": 100, "since": since})
    url = f"{API}/repos/{repo}/issues/{issue}/comments?{query}"
    deadline = time.monotonic() + timeout
    poll_interval = 2.0
    while time.monotonic() < deadline:
        best_record = None
        best_generation = -1
        best_created = ""
        for comment in github_api("GET", url, github_token):
            if (comment.get("user") or {}).get("login") != "github-actions[bot]":
                continue
            body = comment.get("body", "")
            if RENDEZVOUS_MARKER not in body:
                continue
            try:
                item = json.loads(body.split(RENDEZVOUS_MARKER, 1)[1].strip())
                record = item["record"]
                if str(record.get("run_id")) != str(run_id) or record.get("repo") != repo:
                    continue
                if int(record.get("expires", 0)) < time.time():
                    continue
                if record.get("branch") != run.get("head_branch"):
                    continue
                if record.get("head_sha") != run.get("head_sha"):
                    continue
                endpoint = urllib.parse.urlsplit(str(record.get("url", "")))
                allowed_scheme = (
                    endpoint.scheme == "wss" or
                    (allow_plain_ws and endpoint.scheme == "ws")
                )
                if (not allowed_scheme or not endpoint.hostname or
                        endpoint.path not in ("", "/", "/mfrpc")):
                    continue
                generation = record.get("generation")
                epoch = record.get("epoch")
                if require_generation:
                    if type(generation) is not int or generation < 1:
                        continue
                    if not isinstance(epoch, str) or len(epoch) != 32:
                        continue
                    try:
                        bytes.fromhex(epoch)
                    except ValueError:
                        continue
                fingerprint = record.get("tls_fingerprint")
                if require_tls and (
                    not isinstance(fingerprint, str) or len(fingerprint) != 64
                    or any(ch not in "0123456789abcdef" for ch in fingerprint)
                ):
                    continue
                if require_generation:
                    created_at = str(comment.get("created_at") or "")
                    if (generation > best_generation or
                            (generation == best_generation and created_at > best_created)):
                        best_record = record
                        best_generation = generation
                        best_created = created_at
                else:
                    return record if return_record else record["url"]
            except (ValueError, KeyError, TypeError):
                continue
        if best_record is not None:
            return best_record if return_record else best_record["url"]
        # Four workers and any concurrent recovery cohort used to poll the
        # issue-comments endpoint every two seconds each. Back off when the
        # rendezvous is not yet published to avoid creating our own API storm.
        time.sleep(poll_interval)
        poll_interval = min(15.0, poll_interval * 1.5)
    raise TimeoutError("no valid controller rendezvous record appeared")


class BridgeController:
    def __init__(self, workers, repo, run_id, branch, head_sha,
                 certfile, keyfile, source_workers=None, routes=None,
                 expected_reports=1, auth_validator=None,
                 bind="127.0.0.1", port=8765, virtual_ports=None):
        self.repo = repo
        self.run_id = str(run_id)
        self.branch = branch
        self.head_sha = head_sha
        if not certfile or not keyfile:
            raise ValueError("controller TLS certificate and private key are required")
        self.certfile, self.keyfile = certfile, keyfile
        self.auth_validator = auth_validator or verify_worker_github_token
        self.workers = tuple(workers)
        if len(self.workers) < 2 or len(set(self.workers)) != len(self.workers):
            raise ValueError("at least two distinct workers are required")
        self.source_workers = set(source_workers or [self.workers[0]])
        if not self.source_workers or not self.source_workers.issubset(set(self.workers)):
            raise ValueError("source workers must belong to the worker set")
        if routes is None:
            first_source = sorted(self.source_workers)[0]
            routes = {first_source: next(w for w in self.workers if w != first_source)}
        self.routes = dict(routes)
        if set(self.routes) != self.source_workers:
            raise ValueError("each source worker must have exactly one configured target")
        if any(target not in self.workers or target == source
               for source, target in self.routes.items()):
            raise ValueError("route targets must be authorized peer workers")
        if not isinstance(expected_reports, int) or not 1 <= expected_reports <= 64:
            raise ValueError("expected_reports must be in 1..64")
        self.expected_reports = expected_reports
        self.virtual_ports = virtual_ports or VirtualPortRegistry(self.workers)
        self.routed_device = MatrixFlowRoutedDevice(
            self.workers,
            self.virtual_ports.port_services,
            network=str(self.virtual_ports.network),
            run_id=self.run_id,
            lease_seconds=3600,
            registry=self.virtual_ports,
        )
        self.route_sessions = {}
        self.pending = {}
        self.muxes = {}
        self.lock = threading.RLock()
        self.ready = threading.Event()
        self.result = threading.Event()
        self.result_record = {}
        self.route_count = 0
        self.first_route_at = None
        self.last_report_at = None
        self.closed = False
        self.done = threading.Event()
        self.connection_slots = threading.BoundedSemaphore(8)
        owner = self

        class Handler(socketserver.BaseRequestHandler):
            def handle(self):
                if not owner.connection_slots.acquire(blocking=False):
                    self.request.close()
                    print(json.dumps({"event": "worker_connection_limit"}), flush=True)
                    return
                try:
                    owner.handle_client(self.request)
                finally:
                    owner.connection_slots.release()

        class Server(socketserver.ThreadingTCPServer):
            allow_reuse_address = True
            daemon_threads = True

        self.server = Server((bind, port), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    @property
    def port(self):
        return self.server.server_address[1]

    def start(self):
        self.thread.start()
        return self.port

    def handle_client(self, conn):
        ws = None
        node_id = None
        try:
            conn.settimeout(10)
            raw_ws = accept_websocket(conn)
            ws = TLSByteStream(
                raw_ws, server_side=True, certfile=self.certfile, keyfile=self.keyfile
            )
            ws.settimeout(15)
            nonce = secrets.token_hex(24)
            send_frame(ws, {"type": "challenge", "nonce": nonce})
            hello = recv_frame(ws)
            ws.settimeout(None)
            node_id = hello.get("node_id")
            if node_id not in self.workers:
                raise PermissionError("worker ID is not authorized")
            if hello.get("repo") != self.repo or str(hello.get("run_id")) != self.run_id:
                raise PermissionError("worker run identity does not match the controller")
            github_token = hello.get("github_token")
            expected = token_proof(github_token or "", nonce, node_id, self.run_id)
            if not hmac.compare_digest(hello.get("proof") or "", expected):
                raise PermissionError("worker proof-of-possession failed")
            self.auth_validator(github_token, self.repo, self.run_id, node_id,
                                self.branch, self.head_sha)
            with self.lock:
                if node_id in self.pending:
                    raise PermissionError("duplicate worker identity")
                session_id = secrets.token_hex(16)
                self.routed_device.register_authenticated_worker(
                    node_id, node_id, self.run_id, session_id
                )
                self.route_sessions[node_id] = session_id
                self.pending[node_id] = ws
                print(json.dumps({"event": "worker_authenticated", "worker": node_id}), flush=True)
                if len(self.pending) == len(self.workers) and not self.ready.is_set():
                    # Deliver the last raw control frame before MuxTunnel
                    # starts consuming the same TLS byte stream.
                    for worker in self.workers:
                        send_frame(self.pending[worker], {"type": "welcome", "worker": worker})
                    for worker in self.workers:
                        self.muxes[worker] = MuxTunnel(
                            self.pending[worker],
                            on_open=lambda meta, source=worker: self.route_open(source, meta),
                            stream_id_start=1,
                        )
                    self.ready.set()
                    print("ALL_WORKERS_READY", flush=True)
            if self.ready.wait(180):
                self.done.wait(180)
        except Exception as exc:
            print(json.dumps({"event": "worker_connection_error", "error": str(exc)[:240]}), flush=True)
            if ws is not None and not self.ready.is_set():
                # A failed pre-formation session must not reserve the worker ID.
                # Only remove the slot if it still belongs to this exact stream;
                # never let a late handler tear down a replacement connection.
                self.release_pending_worker(node_id, ws)
                ws.close()
            else:
                try:
                    conn.close()
                except OSError:
                    pass

    def release_pending_worker(self, node_id, stream):
        """Free a failed pre-ready identity only when it still owns that slot."""
        if node_id is None:
            return False
        with self.lock:
            if self.ready.is_set() or self.pending.get(node_id) is not stream:
                return False
            self.pending.pop(node_id, None)
            session_id = self.route_sessions.pop(node_id, None)
            if session_id is not None:
                self.routed_device.unregister_worker(node_id, session_id)
            return True

    def route_open(self, source, metadata):
        kind = metadata.get("kind")
        if kind == "vport":
            if source not in self.source_workers:
                raise PermissionError("this worker is not authorized to originate routes")
            session_id = self.route_sessions.get(source)
            if session_id is None:
                raise PermissionError("source worker has no routed-device session")
            self.routed_device.renew_lease(source, session_id)
            route = self.routed_device.resolve(
                source, metadata.get("address"), metadata.get("port")
            )
            target, service = route["destination_worker"], route["service"]
            if self.routes.get(source) != target:
                raise PermissionError("virtual address target is not permitted for this source")
            with self.lock:
                if self.route_count >= 16:
                    raise PermissionError("controller route quota exceeded")
                if self.first_route_at is None:
                    self.first_route_at = time.monotonic()
                self.route_count += 1
                peer = self.muxes.get(target)
            if peer is None:
                raise ConnectionError("target worker is not connected")
            print(json.dumps({"event": "virtual_port_open", "source": source,
                              "target": target, "address": metadata.get("address"),
                              "port": metadata.get("port"), "service": service}), flush=True)
            return peer.open_stream({"kind": "service", "service": service}, timeout=15)

        if kind == "report":
            report_id = metadata.get("report_id")
            if source not in self.source_workers or metadata.get("result") != "PASS":
                raise PermissionError("invalid route result report")
            if not isinstance(report_id, str) or not report_id.startswith(source + "-"):
                raise ValueError("report ID does not match its source worker")
            digest = metadata.get("sha256")
            count = metadata.get("bytes")
            if not isinstance(digest, str) or len(digest) != 64:
                raise ValueError("invalid result digest")
            if not isinstance(count, int) or count <= 0 or count > 4 << 20:
                raise ValueError("invalid result byte count")
            request_count = metadata.get("request_bytes", count)
            elapsed_ms = metadata.get("elapsed_ms")
            if not isinstance(request_count, int) or request_count <= 0 or request_count > 4 << 20:
                raise ValueError("invalid request byte count")
            if elapsed_ms is not None and (
                type(elapsed_ms) is not int or not 1 <= elapsed_ms <= 60000
            ):
                raise ValueError("invalid stream elapsed time")
            with self.lock:
                if report_id in self.result_record:
                    raise PermissionError("duplicate route report")
                self.last_report_at = time.monotonic()
                record = {
                    "source": source, "bytes": count, "request_bytes": request_count,
                    "sha256": digest
                }
                if elapsed_ms is not None:
                    record["elapsed_ms"] = elapsed_ms
                    record["application_mib_s"] = round(
                        (request_count + count) / (elapsed_ms / 1000.0) / (1024 * 1024), 3
                    )
                self.result_record[report_id] = record
                report_count = len(self.result_record)
                if report_count > self.expected_reports:
                    raise PermissionError("unexpected extra route report")
                if report_count == self.expected_reports:
                    self.result.set()
            print(json.dumps({"event": "route_report", "report_id": report_id,
                              "source": source, "bytes": count, "sha256": digest,
                              "completed": report_count}), flush=True)
            left, right = socket.socketpair()
            right.close()
            return left

        raise PermissionError("stream operation is not allowlisted")

    def close(self):
        if self.closed:
            return
        self.closed = True
        self.done.set()
        with self.lock:
            muxes = list(self.muxes.values())
        for mux in muxes:
            # The controller owns session teardown after all route reports arrive.
            # Send the MuxTunnel shutdown marker and wait for peer acknowledgement
            # instead of dropping the TLS/WebSocket socket and logging a false
            # transport failure on every worker.
            mux.close(graceful=True, shutdown_timeout=3.0)
        self.server.shutdown()
        self.server.server_close()
        with self.lock:
            sessions = list(self.route_sessions.items())
            self.route_sessions.clear()
        for worker, session_id in sessions:
            self.routed_device.unregister_worker(worker, session_id)


class EchoHandler(socketserver.BaseRequestHandler):
    def handle(self):
        while True:
            chunk = self.request.recv(32768)
            if not chunk:
                return
            self.request.sendall(chunk.upper())


def service_handler(metadata, echo_address):
    if metadata != {"kind": "service", "service": "echo"}:
        raise PermissionError("worker service is not allowlisted")
    return socket.create_connection(echo_address, timeout=10)


def deny_inbound(metadata):
    raise PermissionError("inbound worker streams are disabled")


def run_worker_session(url, github_token, repo, run_id, node_id, role,
                       target_worker=None, target_address=None, streams=1, timeout=180,
                       tls_fingerprint=None, on_report_sent=None, service_address=None):
    echo_server = None
    if role in ("target", "peer"):
        if service_address is not None:
            if (not isinstance(service_address, tuple) or len(service_address) != 2
                or service_address[0] != "127.0.0.1"
                or type(service_address[1]) is not int
                or not 1024 <= service_address[1] <= 65535):
                raise ValueError("guest service must be an explicit loopback TCP endpoint")
            echo_address = service_address
        else:
            echo_server = socketserver.ThreadingTCPServer(("127.0.0.1", 0), EchoHandler)
            echo_server.daemon_threads = True
            threading.Thread(target=echo_server.serve_forever, daemon=True).start()
            echo_address = echo_server.server_address
    else:
        echo_address = None

    ws = None
    mux = None
    return_after_streams = []
    try:
        if not isinstance(tls_fingerprint, str) or len(tls_fingerprint) != 64:
            raise ValueError("worker requires a controller TLS certificate pin")
        raw_ws = connect_websocket_retry(url, timeout=min(120, timeout))
        ws = TLSByteStream(raw_ws, expected_fingerprint=tls_fingerprint)
        ws.settimeout(25)
        challenge = recv_frame(ws)
        nonce = challenge.get("nonce")
        if challenge.get("type") != "challenge" or not isinstance(nonce, str) or len(nonce) != 48:
            raise PermissionError("controller challenge is invalid")
        send_frame(ws, {"type": "hello", "node_id": node_id, "repo": repo,
                        "run_id": str(run_id), "github_token": github_token,
                        "proof": token_proof(github_token, nonce, node_id, str(run_id))})
        # The controller deliberately sends the welcome only after every
        # authorized worker is connected. Matrix jobs may be queued by hosted
        # runner capacity, so do not use the short TLS-handshake timeout here.
        ws.settimeout(min(180, timeout))
        welcome = recv_frame(ws)
        if welcome.get("type") != "welcome" or welcome.get("worker") != node_id:
            raise PermissionError("controller did not authorize worker session")
        ws.settimeout(None)
        callback = (lambda metadata: service_handler(metadata, echo_address)) if role in ("target", "peer") else deny_inbound
        mux = MuxTunnel(ws, on_open=callback, stream_id_start=2)

        if role in ("source", "peer"):
            if not target_worker or not target_address:
                raise ValueError("source worker requires --target-worker and --target-address")
            if not isinstance(streams, int) or not 1 <= streams <= 4:
                raise ValueError("streams must be in 1..4")

            def transfer_one(index):
                payload = (b"MatrixFlow-remote-route:" + node_id.encode() +
                           b":" + str(index).encode() + b":" + bytes(range(256)) * 4096)
                expected = payload.upper()
                transfer_started = time.monotonic()
                stream = mux.open_stream(
                    {"kind": "vport", "address": target_address,
                     "port": 19391}, timeout=25
                )
                try:
                    stream.settimeout(25)
                    stream.sendall(payload)
                    stream.shutdown(socket.SHUT_WR)
                    parts = []
                    total = 0
                    while True:
                        chunk = stream.recv(32768)
                        if not chunk:
                            break
                        parts.append(chunk)
                        total += len(chunk)
                        if total > 4 << 20:
                            raise ValueError("response exceeds 1 MiB")
                    actual = b"".join(parts)
                    digest = hashlib.sha256(actual).hexdigest()
                    if actual != expected:
                        raise AssertionError("remote TCP response did not match expected bytes")
                    elapsed_ms = max(1, round((time.monotonic() - transfer_started) * 1000))
                    report_id = f"{node_id}-{index}"
                    report = mux.open_stream(
                        {"kind": "report", "report_id": report_id, "result": "PASS",
                         "bytes": len(actual), "request_bytes": len(payload),
                         "elapsed_ms": elapsed_ms, "sha256": digest}, timeout=10
                    )
                    report.close()
                    if on_report_sent is not None:
                        on_report_sent(report_id)
                    application_bytes = len(payload) + len(actual)
                    stream_mib_s = application_bytes / (elapsed_ms / 1000.0) / (1024 * 1024)
                    print(json.dumps({"event": "REMOTE_WORKER_TCP_ROUTE_PASS",
                                      "report_id": report_id, "source": node_id,
                                      "target": target_worker, "request_bytes": len(payload),
                                      "response_bytes": len(actual), "elapsed_ms": elapsed_ms,
                                      "application_mib_s": round(stream_mib_s, 3),
                                      "sha256": digest}), flush=True)
                    return {"report_id": report_id, "bytes": len(actual),
                            "request_bytes": len(payload), "elapsed_ms": elapsed_ms,
                            "sha256": digest}
                finally:
                    stream.close()

            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=streams) as pool:
                return_after_streams = list(pool.map(transfer_one, range(streams)))

        if not mux._closed.wait(timeout):
            raise TimeoutError("controller did not close the worker session")
        if role in ("source", "peer"):
            return {"worker": node_id, "role": role, "route_pass": True,
                    "service_pass": echo_address is not None,
                    "streams": streams, "results": return_after_streams}
        return {"worker": node_id, "role": role, "service_pass": True}
    finally:
        if mux is not None:
            mux.close()
        elif ws is not None:
            ws.close()
        if echo_server is not None:
            echo_server.shutdown()
            echo_server.server_close()


def controller_main(args):
    workers = [item.strip() for item in args.workers.split(",") if item.strip()]
    source_workers = [item.strip() for item in args.source_workers.split(",") if item.strip()]
    routes = {}
    for item in args.routes.split(","):
        source, separator, target = item.strip().partition(":")
        if not separator or not source or not target:
            raise ValueError("routes must use source-worker:target-worker pairs")
        routes[source] = target
    controller = BridgeController(
        workers, args.repo, args.run_id, args.branch, args.head_sha,
        source_workers=source_workers, routes=routes,
        certfile=args.tls_cert, keyfile=args.tls_key,
        expected_reports=args.expected_reports, bind=args.bind, port=args.port
    )
    controller.start()
    publish_rendezvous(
        args.public_url, args.github_token, args.repo, args.run_id,
        args.issue_number, workers, args.timeout + 60, args.branch, args.head_sha,
        tls_fingerprint=certificate_sha256(args.tls_cert)
    )
    print(json.dumps({"event": "controller_listening", "bind": args.bind,
                      "port": controller.port, "workers": workers,
                      "routes": routes, "expected_reports": args.expected_reports}), flush=True)
    try:
        if not controller.ready.wait(args.timeout):
            raise TimeoutError("all remote workers did not authenticate")
        if not controller.result.wait(args.timeout):
            raise TimeoutError(
                f"received {len(controller.result_record)} of {controller.expected_reports} route reports"
            )
        time.sleep(0.5)
        print("REMOTE_TCP_ROUTE_PASS " + json.dumps(controller.result_record), flush=True)
        request_bytes = sum(item.get("request_bytes", item["bytes"])
                            for item in controller.result_record.values())
        response_bytes = sum(item["bytes"] for item in controller.result_record.values())
        wall_seconds = (
            controller.last_report_at - controller.first_route_at
            if controller.first_route_at is not None and controller.last_report_at is not None
            else 0.0
        )
        total_application_bytes = request_bytes + response_bytes
        bandwidth = {
            "streams": len(controller.result_record),
            "request_bytes": request_bytes,
            "response_bytes": response_bytes,
            "application_bytes_both_directions": total_application_bytes,
            "wall_seconds": round(wall_seconds, 6),
            "aggregate_application_mib_s": (
                round(total_application_bytes / wall_seconds / (1024 * 1024), 3)
                if wall_seconds > 0 else None
            ),
            "measurement": "controller-relayed TCP application goodput; request plus verified response bytes",
        }
        print("REMOTE_TCP_ROUTE_BANDWIDTH " + json.dumps(bandwidth), flush=True)
        return 0
    finally:
        controller.close()


def worker_main(args):
    rendezvous = find_rendezvous(
        args.github_token, args.repo, args.run_id, args.issue_number,
        args.timeout, require_tls=True, return_record=True
    )
    url = rendezvous["url"]
    print(json.dumps({"event": "rendezvous_found", "worker": args.node_id,
                      "controller_host": urllib.parse.urlsplit(url).hostname}), flush=True)
    service_address = None
    if args.guest_service_port is not None:
        if type(args.guest_service_port) is not int or not 1024 <= args.guest_service_port <= 65535:
            raise ValueError("guest service port must be in 1024..65535")
        service_address = ("127.0.0.1", args.guest_service_port)
    result = run_worker_session(
        url, args.github_token, args.repo, args.run_id, args.node_id, args.role,
        args.target_worker, args.target_address, args.streams, args.timeout,
        tls_fingerprint=rendezvous["tls_fingerprint"],
        service_address=service_address,
    )
    print(json.dumps({"event": "worker_finished", **result}), flush=True)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="mode", required=True)
    c = subs.add_parser("controller")
    c.add_argument("--bind", default="127.0.0.1")
    c.add_argument("--port", type=int, default=8765)
    c.add_argument("--workers", default="worker-01,worker-02")
    c.add_argument("--source-workers", default="worker-01")
    c.add_argument("--routes", default="worker-01:worker-02")
    c.add_argument("--expected-reports", type=int, default=1)
    c.add_argument("--timeout", type=int, default=180)
    c.add_argument("--public-url", required=True)
    c.add_argument("--tls-cert", required=True,
                    help="ephemeral controller TLS certificate (PEM)")
    c.add_argument("--tls-key", required=True,
                    help="ephemeral controller TLS private key (PEM)")
    c.add_argument("--github-token", default=os.getenv("GITHUB_TOKEN"))
    c.add_argument("--repo", default=os.getenv("GITHUB_REPOSITORY"))
    c.add_argument("--run-id", default=os.getenv("GITHUB_RUN_ID"))
    c.add_argument("--branch", default=os.getenv("GITHUB_REF_NAME"))
    c.add_argument("--head-sha", default=os.getenv("GITHUB_SHA"))
    c.add_argument("--issue-number", type=int, default=526)
    w = subs.add_parser("worker")
    w.add_argument("--node-id", required=True)
    w.add_argument("--role", choices=("source", "target", "peer"), required=True)
    w.add_argument("--target-worker", default="worker-02")
    w.add_argument("--target-address", default="10.254.0.2")
    w.add_argument("--streams", type=int, default=1)
    w.add_argument("--guest-service-port", type=int, default=None,
                   help="route the allowlisted echo service to a guest TCP service on 127.0.0.1")
    w.add_argument("--github-token", default=os.getenv("GITHUB_TOKEN"))
    w.add_argument("--repo", default=os.getenv("GITHUB_REPOSITORY"))
    w.add_argument("--run-id", default=os.getenv("GITHUB_RUN_ID"))
    w.add_argument("--issue-number", type=int, default=526)
    w.add_argument("--timeout", type=int, default=180)
    args = parser.parse_args()
    if args.mode == "controller":
        if not all((args.github_token, args.repo, args.run_id, args.branch, args.head_sha)):
            parser.error("controller requires GitHub token, repo, run ID, branch, and head SHA")
        raise SystemExit(controller_main(args))
    if not all((args.github_token, args.repo, args.run_id)):
        parser.error("worker requires GitHub token, repo, and run ID")
    raise SystemExit(worker_main(args))


if __name__ == "__main__":
    main()

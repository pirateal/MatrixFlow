#!/usr/bin/env python3
"""Outbound-only MatrixFlow user relay client.

The agent never opens a listening port. It establishes HTTPS requests to the
controller, sends bounded MFC1 frames and long-polls for incoming messages.
"""
from __future__ import annotations

import argparse
import http.client
import json
import os
import socket
import ssl
import time
import uuid
from urllib.parse import urlencode, urlsplit

from protocol import DEFAULT_MAX_PAYLOAD_BYTES, decode_frame, encode_frame

RETRYABLE_HTTP_STATUSES = frozenset((502, 503, 504, 520, 521, 522, 523, 524, 525, 526, 530))
HTTP_RETRY_ATTEMPTS = 8
HTTP_RETRY_BASE_DELAY_SECONDS = 0.5
HTTP_RETRY_MAX_DELAY_SECONDS = 4.0

class IPv4HTTPSConnection(http.client.HTTPSConnection):
    """HTTPSConnection that explicitly selects IPv4 on dual-stack runners."""

    def connect(self) -> None:
        addresses = []
        last_error = None
        # Temporary public tunnel hostnames can become visible just before
        # recursive DNS has propagated to every hosted runner resolver.
        for attempt in range(8):
            try:
                addresses = socket.getaddrinfo(
                    self.host, self.port, socket.AF_INET, socket.SOCK_STREAM
                )
                if addresses:
                    break
                last_error = OSError(f"No IPv4 address available for {self.host}")
            except socket.gaierror as exc:
                last_error = exc
            if attempt < 7:
                time.sleep(min(0.5 * (2 ** attempt), 4.0))
        if not addresses:
            if last_error is not None:
                raise last_error
            raise OSError(f"No IPv4 address available for {self.host}")
        for family, socktype, proto, _canonname, sockaddr in addresses:
            sock = socket.socket(family, socktype, proto)
            try:
                sock.settimeout(self.timeout)
                if self.source_address:
                    sock.bind(self.source_address)
                sock.connect(sockaddr)
                self.sock = self._context.wrap_socket(sock, server_hostname=self.host)
                return
            except OSError as exc:
                last_error = exc
                sock.close()
        if last_error is not None:
            raise last_error
        raise OSError(f"No IPv4 address available for {self.host}")

class NetworkAgent:
    def __init__(self, url: str, user_id: str, token: str, timeout: float = 30.0):
        parsed = urlsplit(url)
        if not parsed.hostname:
            raise ValueError("controller URL must include a hostname")
        if parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ValueError("controller URL cannot include credentials, query or fragment")
        self.user_id = user_id
        self.token = token
        self.path_prefix = parsed.path.rstrip("/")
        if parsed.scheme == "https":
            self.connection = IPv4HTTPSConnection(
                parsed.hostname,
                parsed.port or 443,
                timeout=timeout,
                context=ssl.create_default_context(),
            )
        elif parsed.scheme == "http" and parsed.hostname in ("127.0.0.1", "localhost", "::1"):
            self.connection = http.client.HTTPConnection(
                parsed.hostname, parsed.port or 80, timeout=timeout
            )
        else:
            raise ValueError("use HTTPS remotely, or HTTP only on loopback for local tests")
        self.timeout = timeout
        self.max_payload_bytes = DEFAULT_MAX_PAYLOAD_BYTES

    def request(self, method: str, path: str, body: bytes | None = b"",
                content_type: str = "application/json",
                timeout: float | None = None) -> tuple[int, bytes]:
        headers = {
            "Authorization": f"Bearer {self.token}",
            "Accept": "application/json, application/vnd.matrixflow.frame",
            "Connection": "keep-alive",
        }
        if body is not None:
            headers["Content-Type"] = content_type
            headers["Content-Length"] = str(len(body))
        request_timeout = timeout if timeout is not None else self.timeout
        # MFC1 send IDs and ACKs are idempotent, so retrying after an edge
        # timeout/502 cannot enqueue or acknowledge the same message twice.
        # Quick Tunnel edges can briefly return 530 while their origin route
        # is being established; allow a bounded recovery window (~19.5s).
        for attempt in range(HTTP_RETRY_ATTEMPTS):
            previous_timeout = self.connection.timeout
            self.connection.timeout = request_timeout
            if self.connection.sock is not None:
                self.connection.sock.settimeout(request_timeout)
            try:
                self.connection.request(
                    method, f"{self.path_prefix}{path}", body=body, headers=headers
                )
                response = self.connection.getresponse()
                raw = response.read(self.max_payload_bytes + 8192)
                status = response.status
                if status in RETRYABLE_HTTP_STATUSES and attempt + 1 < HTTP_RETRY_ATTEMPTS:
                    delay = min(
                        HTTP_RETRY_BASE_DELAY_SECONDS * (2 ** attempt),
                        HTTP_RETRY_MAX_DELAY_SECONDS,
                    )
                    print(
                        f"MFC_HTTP_RETRY status={status} path={path} "
                        f"attempt={attempt + 1}/{HTTP_RETRY_ATTEMPTS} "
                        f"delay_seconds={delay:.2f}",
                        flush=True,
                    )
                    self.connection.close()
                    time.sleep(delay)
                    continue
                if response.will_close or status in RETRYABLE_HTTP_STATUSES:
                    self.connection.close()
                return status, raw
            except (OSError, http.client.HTTPException) as exc:
                self.connection.close()
                if attempt + 1 >= HTTP_RETRY_ATTEMPTS:
                    raise
                delay = min(
                    HTTP_RETRY_BASE_DELAY_SECONDS * (2 ** attempt),
                    HTTP_RETRY_MAX_DELAY_SECONDS,
                )
                print(
                    f"MFC_HTTP_RETRY error={type(exc).__name__} path={path} "
                    f"attempt={attempt + 1}/{HTTP_RETRY_ATTEMPTS} "
                    f"delay_seconds={delay:.2f}",
                    flush=True,
                )
                time.sleep(delay)
            finally:
                self.connection.timeout = previous_timeout
                if self.connection.sock is not None:
                    self.connection.sock.settimeout(previous_timeout)
        raise RuntimeError("unreachable HTTP retry state")

    @staticmethod
    def parse_json(status: int, raw: bytes) -> dict:
        try:
            value = json.loads(raw.decode("utf-8") or "{}")
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            preview = raw.decode("utf-8", errors="replace").replace("\\r", " ").replace("\\n", " ")
            preview = preview[:240]
            raise RuntimeError(
                f"controller returned invalid JSON (HTTP {status}); body_preview={preview!r}"
            ) from exc
        if not isinstance(value, dict):
            raise RuntimeError(f"controller returned a non-object JSON response (HTTP {status})")
        if status >= 400:
            raise RuntimeError(value.get("error", f"controller HTTP {status}"))
        return value

    def connect(self, agent_name: str = "matrixflow-agent") -> dict:
        body = json.dumps({"agent_name": agent_name}, separators=(",", ":")).encode()
        status, raw = self.request("POST", "/v1/connect", body)
        value = self.parse_json(status, raw)
        self.max_payload_bytes = int(value.get("max_payload_bytes", self.max_payload_bytes))
        return value

    def send(self, recipient: str, payload: bytes,
             content_type: str = "application/octet-stream",
             message_id: str | None = None) -> dict:
        if len(payload) > self.max_payload_bytes:
            raise ValueError("message exceeds controller payload limit")
        message_id = message_id or str(uuid.uuid4())
        metadata = {
            "version": 1,
            "message_id": message_id,
            "from": self.user_id,
            "to": recipient,
            "content_type": content_type,
        }
        frame = encode_frame(metadata, payload, self.max_payload_bytes)
        # A full recipient mailbox is backpressure, not packet loss. Retry
        # the same idempotent message until the receiver drains its queue.
        for attempt in range(8):
            status, raw = self.request(
                "POST", "/v1/send-binary", frame,
                "application/vnd.matrixflow.frame",
            )
            if status == 429 and attempt < 7:
                time.sleep(min(0.05 * (2 ** attempt), 1.0))
                continue
            return self.parse_json(status, raw)
        raise RuntimeError("recipient queue remained full after backpressure retries")

    def receive(
        self, wait_seconds: float = 20.0, acknowledge_id: str | None = None
    ) -> tuple[dict, bytes] | None:
        wait_seconds = min(max(float(wait_seconds), 0.0), 20.0)
        query = {"wait": str(wait_seconds)}
        if acknowledge_id is not None:
            if not isinstance(acknowledge_id, str) or not acknowledge_id:
                raise ValueError("acknowledge_id must be a non-empty string")
            query["ack"] = acknowledge_id
        path = "/v1/poll-binary?" + urlencode(query)
        status, raw = self.request(
            "GET", path, None,
            "application/vnd.matrixflow.frame",
            timeout=max(self.timeout, wait_seconds + 5),
        )
        if status == 204:
            return None
        if status != 200:
            self.parse_json(status, raw)
            raise RuntimeError(f"unexpected poll response: HTTP {status}")
        return decode_frame(raw, self.max_payload_bytes)

    def acknowledge(self, message_id: str) -> dict:
        body = json.dumps({"message_id": message_id}, separators=(",", ":")).encode()
        status, raw = self.request("POST", "/v1/ack", body)
        return self.parse_json(status, raw)

    def status(self) -> dict:
        status, raw = self.request("GET", "/v1/status", None)
        return self.parse_json(status, raw)

    def close(self) -> None:
        self.connection.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="MatrixFlow outbound user relay agent")
    parser.add_argument("--url", required=True, help="controller HTTPS URL (or loopback HTTP for local tests)")
    parser.add_argument("--user-id", required=True)
    parser.add_argument("--token-env", default="MFC_TOKEN", help="environment variable containing this user's token")
    parser.add_argument("--send-to", help="send one text message to another user")
    parser.add_argument("--text", help="message text for --send-to")
    parser.add_argument("--listen", action="store_true", help="long-poll and print incoming messages")
    parser.add_argument("--once", action="store_true", help="exit after receiving one message")
    args = parser.parse_args()

    token = os.environ.get(args.token_env, "")
    if len(token) < 24:
        parser.error(f"{args.token_env} must contain a user token of at least 24 characters")
    if bool(args.send_to) != (args.text is not None):
        parser.error("--send-to and --text must be provided together")
    if not args.listen and not args.send_to:
        parser.error("choose --send-to/--text, --listen, or both")

    agent = NetworkAgent(args.url, args.user_id, token)
    try:
        connection = agent.connect()
        print(f"MFC_CONNECTED user={connection['user_id']} protocol={connection['protocol']}")
        if args.send_to:
            result = agent.send(
                args.send_to, args.text.encode("utf-8"), "text/plain; charset=utf-8"
            )
            print(json.dumps({"sent": True, **result}, sort_keys=True))
        if args.listen:
            while True:
                incoming = agent.receive(20)
                if incoming is None:
                    continue
                metadata, payload = incoming
                try:
                    if metadata.get("content_type", "").startswith("text/"):
                        display = payload.decode("utf-8", errors="replace")
                    else:
                        display = f"<{len(payload)} binary bytes>"
                    print(json.dumps({
                        "from": metadata.get("from"),
                        "message_id": metadata.get("message_id"),
                        "sequence": metadata.get("sequence"),
                        "content_type": metadata.get("content_type"),
                        "message": display,
                    }, ensure_ascii=False), flush=True)
                finally:
                    agent.acknowledge(metadata["message_id"])
                if args.once:
                    break
    except KeyboardInterrupt:
        return 0
    finally:
        agent.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

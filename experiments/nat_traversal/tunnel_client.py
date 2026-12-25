#!/usr/bin/env python3
"""Send a small authenticated request through a MatrixFlow public tunnel."""
from __future__ import annotations

import argparse
import http.client
import json
import secrets
import socket
import ssl
import sys
from urllib.parse import urlsplit


class IPv4HTTPSConnection(http.client.HTTPSConnection):
    """HTTPS connection that explicitly selects IPv4 on dual-stack runners."""

    def connect(self) -> None:
        addresses = socket.getaddrinfo(
            self.host, self.port, socket.AF_INET, socket.SOCK_STREAM
        )
        last_error = None
        for family, socktype, proto, _canonname, sockaddr in addresses:
            sock = socket.socket(family, socktype, proto)
            try:
                sock.settimeout(self.timeout)
                if self.source_address:
                    sock.bind(self.source_address)
                sock.connect(sockaddr)
                self.sock = self._context.wrap_socket(
                    sock, server_hostname=self.host
                )
                return
            except OSError as exc:
                last_error = exc
                sock.close()
        if last_error is not None:
            raise last_error
        raise OSError(f"No IPv4 address available for {self.host}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True, help="Temporary public tunnel base URL")
    parser.add_argument("--token", required=True, help="One-run access token")
    parser.add_argument("--worker", default="peer-worker")
    parser.add_argument("--timeout", type=float, default=10.0)
    args = parser.parse_args()

    parsed = urlsplit(args.url)
    if parsed.scheme != "https" or not parsed.hostname:
        parser.error("public tunnel URL must be an HTTPS URL with a hostname")
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        parser.error("URL credentials, query strings, and fragments are not accepted")

    nonce = secrets.token_hex(16)
    payload = {
        "worker": args.worker,
        "nonce": nonce,
        "payload": "MATRIXFLOW_NAT_TRAVERSAL_ROUNDTRIP",
    }
    body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    path = f"{parsed.path.rstrip('/')}/mfrc/v1/{args.token}"
    connection = IPv4HTTPSConnection(
        parsed.hostname,
        parsed.port or 443,
        timeout=args.timeout,
        context=ssl.create_default_context(),
    )

    try:
        connection.request(
            "POST",
            path,
            body=body,
            headers={"Content-Type": "application/json", "Accept": "application/json"},
        )
        response = connection.getresponse()
        response_body = response.read(8192)
        status = response.status
        result = json.loads(response_body)
    except (OSError, ssl.SSLError, http.client.HTTPException, json.JSONDecodeError) as exc:
        print(f"TUNNEL_ROUNDTRIP=FAIL reason={type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    finally:
        connection.close()

    valid = (
        status == 200
        and result.get("ok") is True
        and result.get("received_worker") == args.worker
        and result.get("echo_nonce") == nonce
        and result.get("payload") == payload["payload"]
        and isinstance(result.get("response_token"), str)
    )
    if not valid:
        print(f"TUNNEL_ROUNDTRIP=FAIL reason=response_validation http_status={status}")
        return 1

    print("TUNNEL_ROUNDTRIP=PASS")
    print(f"HTTP_STATUS={status}")
    print(f"REQUEST_BYTES={len(body)}")
    print(f"RESPONSE_BYTES={len(response_body)}")
    print("REQUEST_AND_REPLY_BOTH_TRAVERSED_TUNNEL=PASS")
    print("IP_FAMILY=IPv4")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Send a small authenticated request through a MatrixFlow public tunnel."""
from __future__ import annotations

import argparse
import json
import secrets
import sys
import urllib.error
import urllib.request


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True, help="Temporary public tunnel base URL")
    parser.add_argument("--token", required=True, help="One-run access token")
    parser.add_argument("--worker", default="peer-worker")
    parser.add_argument("--timeout", type=float, default=10.0)
    args = parser.parse_args()

    if not args.url.startswith("https://"):
        parser.error("public tunnel URL must use HTTPS")
    nonce = secrets.token_hex(16)
    payload = {
        "worker": args.worker,
        "nonce": nonce,
        "payload": "MATRIXFLOW_NAT_TRAVERSAL_ROUNDTRIP",
    }
    body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    request = urllib.request.Request(
        f"{args.url.rstrip('/')}/mfrc/v1/{args.token}",
        data=body,
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(request, timeout=args.timeout) as response:
            result = json.loads(response.read(8192))
            status = response.status
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        print(f"TUNNEL_ROUNDTRIP=FAIL reason={type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    valid = (
        status == 200
        and result.get("ok") is True
        and result.get("received_worker") == args.worker
        and result.get("echo_nonce") == nonce
        and result.get("payload") == payload["payload"]
        and isinstance(result.get("response_token"), str)
    )
    if not valid:
        print("TUNNEL_ROUNDTRIP=FAIL reason=response_validation")
        return 1

    print("TUNNEL_ROUNDTRIP=PASS")
    print(f"REQUEST_BYTES={len(body)}")
    print(f"RESPONSE_BYTES={len(json.dumps(result).encode('utf-8'))}")
    print("REQUEST_AND_REPLY_BOTH_TRAVERSED_TUNNEL=PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

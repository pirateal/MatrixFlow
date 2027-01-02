#!/usr/bin/env python3
"""Create a one-time API credential and store only its SHA-256 digest."""
from __future__ import annotations
import argparse
import hashlib
import json
import secrets
from pathlib import Path

SCOPES = {"status:read", "tasks:submit", "tasks:read"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("identity", help="AI identity label, e.g. research-agent")
    parser.add_argument("--scopes", default="status:read,tasks:submit,tasks:read")
    parser.add_argument("--output", default="var/hypercloud/ai_identities.json")
    args = parser.parse_args()
    scopes = sorted(set(args.scopes.split(",")))
    if not args.identity or len(args.identity) > 64 or not args.identity.replace("-", "").replace("_", "").replace(".", "").isalnum():
        raise SystemExit("Invalid identity label")
    if not scopes or not set(scopes) <= SCOPES:
        raise SystemExit("Allowed scopes: " + ", ".join(sorted(SCOPES)))
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        try:
            identities = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            raise SystemExit("Identity file is unreadable; refusing to overwrite")
    else:
        identities = {}
    if not isinstance(identities, dict) or args.identity in identities:
        raise SystemExit("Identity already exists or identity file is invalid")
    token = "mfai_" + secrets.token_urlsafe(36)
    identities[args.identity] = {
        "token_sha256": hashlib.sha256(token.encode()).hexdigest(),
        "scopes": scopes,
        "enabled": True,
    }
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(identities, indent=2) + "\n")
    temporary.chmod(0o600)
    temporary.replace(path)
    path.chmod(0o600)
    print("Identity:", args.identity)
    print("Scopes:", ", ".join(scopes))
    print("API token (copy now; it cannot be recovered):")
    print(token)


if __name__ == "__main__":
    main()

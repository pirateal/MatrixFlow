#!/usr/bin/env python3
"""Prepare local workstation folders and a password-free loopback configuration."""
from __future__ import annotations
import argparse
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STATE = ROOT / "state"
ROLES = ("coordinator", "architect", "planner", "coder", "reviewer", "operations")


def ensure_setup() -> None:
    (STATE / "webtop").mkdir(parents=True, exist_ok=True)
    (STATE / "code-server").mkdir(parents=True, exist_ok=True)
    for role in ROLES:
        (STATE / "workspaces" / role).mkdir(parents=True, exist_ok=True)
    code_config = STATE / "code-server" / ".config" / "code-server" / "config.yaml"
    code_config.parent.mkdir(parents=True, exist_ok=True)
    # Local UI ports are loopback-only; hosted access uses the reverse-proxy
    # session cookie. Avoid a second, separate Code-server password prompt.
    code_config.write_text(
        "bind-addr: 0.0.0.0:8443\\n"
        "auth: none\\n"
        "cert: false\\n",
        encoding="utf-8"
    )
    env_file = ROOT / ".env"
    if env_file.exists():
        print("Existing local .env preserved.")
        return
    content = "TZ=Australia/Sydney\nPUID=1000\nPGID=1000\n"
    env_file.write_text(content, encoding="utf-8")
    print("Created local workstation configuration. No login passwords are required.")


def check_ollama(url: str = "http://127.0.0.1:11434") -> bool:
    try:
        request = urllib.request.Request(url.rstrip("/") + "/api/version")
        with urllib.request.urlopen(request, timeout=2) as response:
            print("Ollama is reachable: " + response.read(256).decode("utf-8", "replace"))
        return True
    except Exception as exc:
        print("Host Ollama is not reachable: " + str(exc)[:180])
        return False


def wait_api(url: str = "http://127.0.0.1:8765/healthz") -> bool:
    for _ in range(30):
        try:
            with urllib.request.urlopen(url, timeout=1) as response:
                if response.status == 200:
                    print("Workstation API is ready.")
                    return True
        except Exception:
            time.sleep(1)
    print("Workstation API did not become ready.")
    return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ensure-env", action="store_true")
    parser.add_argument("--check-ollama", action="store_true")
    parser.add_argument("--wait-api", action="store_true")
    args = parser.parse_args()
    if args.ensure_env or not (args.check_ollama or args.wait_api):
        ensure_setup()
    if args.check_ollama:
        raise SystemExit(0 if check_ollama() else 1)
    if args.wait_api:
        raise SystemExit(0 if wait_api() else 1)


if __name__ == "__main__":
    main()

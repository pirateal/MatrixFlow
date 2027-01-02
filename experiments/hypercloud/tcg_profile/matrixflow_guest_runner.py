#!/usr/bin/env python3
"""Explicit QEMU TCG Linux-user fallback for bounded guest processes.

This is not a full-system VM: QEMU user mode translates a guest Linux process
and delegates host-kernel services through its syscall translation layer.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import sys
import time


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("qemu-tcg-user",), required=True)
    parser.add_argument("--qemu", required=True, help="QEMU user-mode executable")
    parser.add_argument("--guest", required=True, help="Guest Linux ELF executable")
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("guest_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()

    qemu = pathlib.Path(args.qemu)
    guest = pathlib.Path(args.guest)
    if not qemu.is_file() or not os.access(qemu, os.X_OK):
        parser.error(f"QEMU executable is missing or not executable: {qemu}")
    if not guest.is_file():
        parser.error(f"guest executable does not exist: {guest}")
    if not (0 < args.timeout <= 3600):
        parser.error("--timeout must be in (0, 3600] seconds")

    guest_args = args.guest_args
    if guest_args and guest_args[0] == "--":
        guest_args = guest_args[1:]
    command = [str(qemu.resolve()), str(guest.resolve()), *guest_args]
    started = time.monotonic_ns()
    try:
        completed = subprocess.run(
            command, check=False, capture_output=True, text=True,
            timeout=args.timeout,
        )
        elapsed = time.monotonic_ns() - started
        if completed.stdout:
            sys.stdout.write(completed.stdout)
            sys.stdout.flush()
        if completed.stderr:
            sys.stderr.write(completed.stderr)
            sys.stderr.flush()
        report = {
            "type": "matrixflow_guest_backend_result",
            "backend": "qemu-tcg-user",
            "scope": "linux-user-process",
            "kvm_used": False,
            "guest": str(guest.resolve()),
            "qemu": str(qemu.resolve()),
            "exit_code": completed.returncode,
            "elapsed_ns": elapsed,
            "status": "PASS" if completed.returncode == 0 else "GUEST_EXIT_NONZERO",
        }
        print(json.dumps(report, sort_keys=True))
        return completed.returncode
    except subprocess.TimeoutExpired:
        elapsed = time.monotonic_ns() - started
        print(json.dumps({
            "type": "matrixflow_guest_backend_result",
            "backend": "qemu-tcg-user",
            "scope": "linux-user-process",
            "kvm_used": False,
            "guest": str(guest.resolve()),
            "qemu": str(qemu.resolve()),
            "exit_code": 124,
            "elapsed_ns": elapsed,
            "status": "TIMEOUT",
        }, sort_keys=True))
        return 124


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""MatrixFlow Distributed Workstation CLI (controller-side MVP).

The shell command opens a normal shell on the controller only. Remote worker
execution is deliberately delegated to the authenticated pool protocol and is
not implemented as arbitrary SSH or unrestricted shell forwarding here.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import shlex
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from pool_manager import HardwarePool


def _pool(args) -> HardwarePool:
    return HardwarePool(args.db)


def _workspace(args) -> Path:
    root = Path(args.workspace).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    return root


def command_init(args) -> int:
    root = _workspace(args)
    for name in ("projects", "inbox", "results", "packages", "scratch"):
        (root / name).mkdir(exist_ok=True)
    marker = root / ".matrixflow-workspace"
    if not marker.exists():
        marker.write_text("MatrixFlow shared workspace root\\n", encoding="utf-8")
    print(json.dumps({"workspace": str(root), "created": True}, indent=2))
    return 0


def command_status(args) -> int:
    snapshot = _pool(args).snapshot()
    workers = snapshot["workers"]
    total_cpus = 0
    total_ram = 0
    for worker in workers:
        inv = worker.get("inventory") or {}
        total_cpus += int((inv.get("cpu") or {}).get("logical_cpus") or 0)
        total_ram += int((inv.get("memory") or {}).get("memtotal_bytes") or 0)
    result = {
        "controller": {"hostname": platform.node(), "platform": platform.platform()},
        "workspace": str(_workspace(args)),
        "pool": snapshot["pool"],
        "registered_workers": len(workers),
        "reported_logical_cpus": total_cpus,
        "reported_memory_bytes": total_ram,
        "tasks": snapshot["tasks"],
    }
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


def command_nodes(args) -> int:
    workers = _pool(args).snapshot()["workers"]
    if not workers:
        print("No workers registered.")
        return 0
    print(f"{'WORKER':24} {'ROLE':9} {'STATUS':9} {'ARCH':12} {'CPU':>5} {'RAM GiB':>8}")
    for w in workers:
        inv = w.get("inventory") or {}
        cpu = inv.get("cpu") or {}
        mem = inv.get("memory") or {}
        ram = int(mem.get("memtotal_bytes") or 0) / (1024 ** 3)
        print(f"{w['worker_id'][:24]:24} {w['role']:9} {w['status']:9} "
              f"{w['architecture'][:12]:12} {int(cpu.get('logical_cpus') or 0):5d} {ram:8.2f}")
    return 0


def command_jobs(args) -> int:
    print(json.dumps(_pool(args).snapshot()["tasks"], indent=2, sort_keys=True))
    return 0


def command_files(args) -> int:
    root = _workspace(args)
    entries = []
    for path in sorted(root.rglob("*")):
        if path.is_symlink() or not path.is_file():
            continue
        entries.append({"path": path.relative_to(root).as_posix(), "size_bytes": path.stat().st_size})
    print(json.dumps({"workspace": str(root), "files": entries}, indent=2))
    return 0


def command_shell(args) -> int:
    root = _workspace(args)
    shell = os.environ.get("SHELL") or ("/bin/bash" if Path("/bin/bash").exists() else "/bin/sh")
    print(f"MatrixFlow controller shell: {shell}", flush=True)
    print(f"Workspace: {root}", flush=True)
    return subprocess.call([shell], cwd=root)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mf", description="MatrixFlow Distributed Workstation")
    parser.add_argument("--db", default=os.environ.get("MATRIXFLOW_POOL_DB", "matrixflow-pool.sqlite3"),
                        help="SQLite pool database used by the controller")
    parser.add_argument("--workspace", default=os.environ.get("MATRIXFLOW_WORKSPACE", "./matrixflow-workspace"),
                        help="controller workspace directory")
    sub = parser.add_subparsers(dest="command", required=True)
    for name, handler, help_text in (
        ("init", command_init, "create the shared workspace layout"),
        ("status", command_status, "show controller and aggregate pool status"),
        ("nodes", command_nodes, "list registered hardware workers"),
        ("jobs", command_jobs, "show distributed task counts"),
        ("files", command_files, "list files in the workspace"),
        ("shell", command_shell, "open a shell on the controller in the workspace"),
    ):
        item = sub.add_parser(name, help=help_text)
        item.set_defaults(handler=handler)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.handler(args)


if __name__ == "__main__":
    raise SystemExit(main())

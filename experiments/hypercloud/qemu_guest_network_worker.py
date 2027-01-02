#!/usr/bin/env python3
"""Prepare/stop a disposable HyperCloud VM with a loopback-only guest TCP service."""
from __future__ import annotations
import argparse
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def prepare(architecture: str, work: Path) -> dict:
    if architecture not in ("x86_64", "aarch64"):
        raise ValueError("architecture must be x86_64 or aarch64")
    work.mkdir(parents=True, exist_ok=True)
    image_root = work / "images"
    image_id = "guest-network-" + architecture
    image = image_root / image_id
    service_bin = work / "guest-echo"
    compiler = os.environ.get("CC", "cc")
    subprocess.run([compiler, "-O2", "-static", "-std=c11", "-Wall", "-Wextra",
                    "-Werror", str(ROOT / "guest_tcp_echo.c"), "-o", str(service_bin)],
                   check=True)
    if not image.exists():
        env = dict(os.environ)
        env["HYPERCLOUD_GUEST_SERVICE_BIN"] = str(service_bin)
        subprocess.run(["sudo", "env", f"HYPERCLOUD_GUEST_SERVICE_BIN={service_bin}",
                        "bash", str(ROOT / "build_busybox_vm_image.sh"),
                        image_id, str(image_root), "16M"], check=True, env=env)
        subprocess.run(["sudo", "chown", "-R", f"{os.getuid()}:{os.getgid()}",
                        str(image_root)], check=True)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        host_port = sock.getsockname()[1]
    vm_id = "vm-net-" + architecture
    spec = {
        "vm_id": vm_id,
        "architecture": architecture,
        "vcpus": 1,
        "memory_mb": 256,
        "kernel_path": str(image / "kernel"),
        "initramfs_path": str(image / "initramfs"),
        "disk_path": str(image / "disk.raw"),
        "acceleration": "tcg",
        "timeout_seconds": 180,
        "network": {"mode": "user", "services": [
            {"name": "echo", "guest_port": 19391, "host_port": host_port}
        ]},
    }
    (work / "vm-spec.json").write_text(json.dumps(spec, indent=2), encoding="utf-8")
    from microvm_manager import MicroVmManager
    manager = MicroVmManager(work / "vm.sqlite3", work / "logs",
                             max_total_vcpus=2, max_total_memory_mb=512)
    manager.start(spec)
    log = work / "logs" / f"{vm_id}.serial.log"
    deadline = time.monotonic() + 45
    payload = b"hypercloud-guest-network-" + architecture.encode()
    expected = payload.upper()
    last_error = None
    while time.monotonic() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", host_port), timeout=2) as conn:
                conn.settimeout(3)
                conn.sendall(payload)
                conn.shutdown(socket.SHUT_WR)
                received = bytearray()
                while True:
                    chunk = conn.recv(4096)
                    if not chunk:
                        break
                    received.extend(chunk)
            if bytes(received) == expected:
                report = {"vm_id": vm_id, "architecture": architecture,
                          "host_service_address": "127.0.0.1", "host_service_port": host_port,
                          "guest_service_port": 19391, "guest_network_mode": "user",
                          "loopback_only": True, "echo_verified": True}
                (work / "guest-network-ready.json").write_text(
                    json.dumps(report, sort_keys=True) + "\n", encoding="utf-8")
                print("HYPERCLOUD_GUEST_NETWORK_READY " + json.dumps(report), flush=True)
                return report
        except OSError as exc:
            last_error = type(exc).__name__
        if log.exists() and "MATRIXFLOW_HYPERCLOUD_GUEST_TCP_ECHO_READY" not in log.read_text(errors="replace"):
            time.sleep(0.25)
        else:
            time.sleep(0.5)
    try:
        manager.stop(vm_id)
    except Exception:
        pass
    tail = log.read_text(errors="replace")[-4000:] if log.exists() else ""
    raise RuntimeError(f"guest TCP service did not become ready (last_error={last_error}); serial log:\n{tail}")


def stop(work: Path, architecture: str) -> None:
    from microvm_manager import MicroVmManager
    manager = MicroVmManager(work / "vm.sqlite3", work / "logs",
                             max_total_vcpus=2, max_total_memory_mb=512)
    result = manager.stop("vm-net-" + architecture)
    print("HYPERCLOUD_GUEST_NETWORK_STOPPED " + json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("start", "stop"))
    parser.add_argument("--architecture", required=True)
    parser.add_argument("--workdir", required=True)
    args = parser.parse_args()
    work = Path(args.workdir).resolve()
    if args.action == "start":
        prepare(args.architecture, work)
    else:
        stop(work, args.architecture)


if __name__ == "__main__":
    main()

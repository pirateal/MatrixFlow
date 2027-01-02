#!/usr/bin/env python3
"""Typed, bounded QEMU microVM command builder for MatrixFlow HyperCloud.

Dry-run is the default. Guest launch requires the explicit --execute flag.
The builder intentionally does not accept arbitrary QEMU arguments, shell
commands, host mounts, or guest networking.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shutil
import stat
import subprocess
import sys
from pathlib import Path
from typing import Any

from guest_network import GuestNetworkError, qemu_network_args, validate_network_profile

QEMU_BINARIES = {
    "x86_64": "qemu-system-x86_64",
    "aarch64": "qemu-system-aarch64",
}
ALLOWED_FIELDS = {
    "vm_id", "architecture", "vcpus", "memory_mb", "kernel_path",
    "initramfs_path", "disk_path", "acceleration", "timeout_seconds",
    "network",
}
VM_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,47}$")


class VmSpecError(ValueError):
    """Raised when a VM request violates the supported profile."""


def normalize_architecture(value: str) -> str:
    aliases = {"amd64": "x86_64", "x86_64": "x86_64", "arm64": "aarch64", "aarch64": "aarch64"}
    return aliases.get(value.lower(), value.lower())


def existing_file(value: Any, field: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise VmSpecError(f"{field} must be a non-empty path string")
    path = Path(value).expanduser().resolve()
    if not path.is_file():
        raise VmSpecError(f"{field} must refer to an existing regular file: {path}")
    return path


def validate_spec(raw: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise VmSpecError("VM specification must be a JSON object")
    unknown = sorted(set(raw) - ALLOWED_FIELDS)
    if unknown:
        raise VmSpecError(f"Unsupported VM fields: {', '.join(unknown)}")
    required = ALLOWED_FIELDS
    missing = sorted(required - set(raw))
    if missing:
        raise VmSpecError(f"Missing VM fields: {', '.join(missing)}")

    vm_id = raw["vm_id"]
    if not isinstance(vm_id, str) or not VM_ID_RE.fullmatch(vm_id):
        raise VmSpecError("vm_id must be 1-48 safe ASCII letters, digits, '.', '_' or '-'")

    architecture = normalize_architecture(str(raw["architecture"]))
    if architecture not in QEMU_BINARIES:
        raise VmSpecError("architecture must be x86_64 or aarch64")

    vcpus = raw["vcpus"]
    memory_mb = raw["memory_mb"]
    timeout_seconds = raw["timeout_seconds"]
    for name, value, low, high in (
        ("vcpus", vcpus, 1, 2),
        ("memory_mb", memory_mb, 128, 1024),
        ("timeout_seconds", timeout_seconds, 1, 300),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
            raise VmSpecError(f"{name} must be an integer between {low} and {high}")

    acceleration = raw["acceleration"]
    if not isinstance(acceleration, str) or acceleration not in {"tcg", "kvm"}:
        raise VmSpecError("acceleration must be 'tcg' or 'kvm'")
    try:
        network = validate_network_profile(raw["network"])
    except GuestNetworkError as exc:
        raise VmSpecError(str(exc)) from exc

    kernel = existing_file(raw["kernel_path"], "kernel_path")
    initramfs = existing_file(raw["initramfs_path"], "initramfs_path")
    disk = existing_file(raw["disk_path"], "disk_path")
    disk_size = disk.stat().st_size
    if disk_size < 1024 * 1024 or disk_size > 2 * 1024 * 1024 * 1024:
        raise VmSpecError("disk_path must be a pre-created raw disk between 1 MiB and 2 GiB")

    return {
        "vm_id": vm_id,
        "architecture": architecture,
        "vcpus": vcpus,
        "memory_mb": memory_mb,
        "kernel_path": str(kernel),
        "initramfs_path": str(initramfs),
        "disk_path": str(disk),
        "acceleration": acceleration,
        "timeout_seconds": timeout_seconds,
        "network": network,
    }


def kvm_is_accessible(device: Path = Path("/dev/kvm")) -> bool:
    try:
        info = device.stat()
        return stat.S_ISCHR(info.st_mode) and os.access(device, os.R_OK | os.W_OK)
    except OSError:
        return False


def build_command(
    spec: dict[str, Any],
    *,
    qemu_binary: str | None = None,
    host_architecture: str | None = None,
    kvm_device: Path = Path("/dev/kvm"),
) -> list[str]:
    """Build argv without shell interpretation or caller-controlled flags."""
    vm = validate_spec(spec)
    host_arch = normalize_architecture(host_architecture or platform.machine())
    if host_arch != vm["architecture"]:
        raise VmSpecError("Cross-architecture guests are not supported by this profile")

    binary_name = QEMU_BINARIES[vm["architecture"]]
    resolved_binary = qemu_binary or shutil.which(binary_name)
    if not resolved_binary:
        raise VmSpecError(f"Required QEMU binary is unavailable: {binary_name}")

    if vm["acceleration"] == "kvm" and not kvm_is_accessible(kvm_device):
        raise VmSpecError("KVM requested but /dev/kvm is not an accessible character device")

    if vm["architecture"] == "x86_64":
        machine, console, disk_device = "q35", "ttyS0", "virtio-blk-pci"
    else:
        machine, console, disk_device = "virt", "ttyAMA0", "virtio-blk-device"

    args = [
        str(resolved_binary),
        "-name", vm["vm_id"],
        "-nodefaults",
        "-machine", f"{machine},accel={vm['acceleration']}",
        "-cpu", "max",
        "-m", f"{vm['memory_mb']}M",
        "-smp", str(vm["vcpus"]),
        "-kernel", vm["kernel_path"],
        "-initrd", vm["initramfs_path"],
        "-append", f"console={console} rdinit=/init panic=-1",
        "-drive", f"file={vm['disk_path']},if=none,id=vdisk,format=raw",
        "-device", f"{disk_device},drive=vdisk",
        "-display", "none",
        "-serial", "stdio",
        "-monitor", "none",
        "-no-reboot",
    ]
    args.extend(qemu_network_args(vm["network"], vm["architecture"]))
    return args


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", required=True, help="Path to a typed VM JSON specification")
    parser.add_argument("--execute", action="store_true", help="Actually launch the VM; dry-run is default")
    args = parser.parse_args()

    try:
        raw = json.loads(Path(args.spec).read_text(encoding="utf-8"))
        vm = validate_spec(raw)
        argv = build_command(vm)
    except (OSError, json.JSONDecodeError, VmSpecError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}), file=sys.stderr)
        return 2

    print(json.dumps({
        "ok": True,
        "vm_id": vm["vm_id"],
        "architecture": vm["architecture"],
        "acceleration": vm["acceleration"],
        "network": vm["network"],
        "execution": "launch" if args.execute else "dry_run",
        "argv": argv,
    }, indent=2), flush=True)

    if not args.execute:
        return 0

    try:
        result = subprocess.run(argv, check=False, timeout=vm["timeout_seconds"])
    except subprocess.TimeoutExpired:
        print(f"VM {vm['vm_id']} exceeded its {vm['timeout_seconds']} second lifetime limit.", file=sys.stderr)
        return 124
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())

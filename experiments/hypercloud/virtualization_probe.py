#!/usr/bin/env python3
"""Read-only host virtualization capability probe for MatrixFlow HyperCloud.

No packages are installed, no services are started, and no host configuration
is changed. The result is suitable for worker inventory and CI artifacts.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import stat
import subprocess
from pathlib import Path
from typing import Any

PROBE_VERSION = 1
ARCH_ALIASES = {
    "x86_64": "x86_64",
    "amd64": "x86_64",
    "aarch64": "aarch64",
    "arm64": "aarch64",
}
QEMU_CANDIDATES = {
    "x86_64": ("qemu-system-x86_64",),
    "aarch64": ("qemu-system-aarch64", "qemu-system-arm"),
}


def read_cpu_flags(cpuinfo_path: Path = Path("/proc/cpuinfo")) -> list[str]:
    """Return virtualization-related CPU flags without assuming their presence."""
    try:
        text = cpuinfo_path.read_text(encoding="utf-8", errors="replace").lower()
    except OSError:
        return []
    found: set[str] = set()
    for line in text.splitlines():
        key, sep, value = line.partition(":")
        if sep and key.strip() in {"flags", "features"}:
            found.update(value.split())
    return sorted(found.intersection({"vmx", "svm", "virt"}))


def kvm_evidence(device: Path = Path("/dev/kvm")) -> dict[str, Any]:
    exists = device.exists()
    is_character_device = False
    accessible = False
    if exists:
        try:
            is_character_device = stat.S_ISCHR(device.stat().st_mode)
            accessible = os.access(device, os.R_OK | os.W_OK)
        except OSError:
            pass
    return {
        "device": str(device),
        "present": exists,
        "character_device": is_character_device,
        "accessible": accessible,
        "usable": bool(exists and is_character_device and accessible),
    }


def classify_capability(
    architecture: str,
    kvm_usable: bool,
    qemu_binaries: list[str],
) -> tuple[str, list[str]]:
    reasons: list[str] = []
    if kvm_usable and qemu_binaries:
        return "kvm", ["accessible /dev/kvm character device", "matching QEMU system emulator available"]
    if kvm_usable and not qemu_binaries:
        return "unavailable", ["KVM device is accessible but the matching QEMU system emulator is missing"]
    if qemu_binaries:
        reasons.append("KVM unavailable; QEMU system emulator is available for TCG")
        return "tcg", reasons
    reasons.append("no accessible KVM device and no matching QEMU system emulator")
    if architecture not in QEMU_CANDIDATES:
        reasons.append("host architecture is not in the probe's supported host map")
    return "unavailable", reasons


def probe(
    kvm_device: Path = Path("/dev/kvm"),
    cpuinfo_path: Path = Path("/proc/cpuinfo"),
) -> dict[str, Any]:
    machine_raw = platform.machine().lower()
    architecture = ARCH_ALIASES.get(machine_raw, machine_raw or "unknown")
    flags = read_cpu_flags(cpuinfo_path)
    kvm = kvm_evidence(kvm_device)
    binaries = []
    for name in QEMU_CANDIDATES.get(architecture, ()):
        resolved = shutil.which(name)
        if resolved:
            binaries.append({"name": name, "path": resolved})
    mode, reasons = classify_capability(
        architecture, bool(kvm["usable"]), [item["name"] for item in binaries]
    )
    libvirt_client = shutil.which("virsh")
    libvirt_socket_paths = (
        Path("/run/libvirt/libvirt-sock"),
        Path("/var/run/libvirt/libvirt-sock"),
    )
    libvirt_sockets = [str(path) for path in libvirt_socket_paths if path.exists()]
    memory_bytes = None
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                memory_bytes = int(line.split()[1]) * 1024
                break
    except (OSError, ValueError, IndexError):
        pass
    return {
        "probe_version": PROBE_VERSION,
        "host": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": machine_raw,
            "architecture": architecture,
            "cpu_virtualization_flags": flags,
            "memory_bytes": memory_bytes,
        },
        "virtualization": {
            "mode": mode,
            "kvm": kvm,
            "qemu_system_binaries": binaries,
            "libvirt": {
                "client_path": libvirt_client,
                "socket_paths": libvirt_sockets,
                "client_available": bool(libvirt_client),
                "socket_available": bool(libvirt_sockets),
            },
            "reasons": reasons,
        },
        "mutations_performed": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pretty", action="store_true", help="Pretty-print JSON")
    parser.add_argument(
        "--require-kvm", action="store_true",
        help="Exit with status 2 unless hardware-assisted KVM is accessible",
    )
    args = parser.parse_args()
    result = probe()
    print(json.dumps(result, indent=2 if args.pretty else None, sort_keys=True))
    if args.require_kvm and result["virtualization"]["mode"] != "kvm":
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

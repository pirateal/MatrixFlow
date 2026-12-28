#!/usr/bin/env python3
"""Identify the filesystem backing a path and run a small verified file-I/O probe.

The benchmark intentionally uses ordinary buffered filesystem I/O plus fsync.
It is diagnostic only: data may be served by the OS page cache, and no physical
NVMe claim is made unless the mount source maps to a visible NVMe block device.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any


def run_command(arguments: list[str]) -> tuple[int, str, str]:
    try:
        completed = subprocess.run(
            arguments,
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
        return completed.returncode, completed.stdout.strip(), completed.stderr.strip()
    except (OSError, subprocess.TimeoutExpired) as exc:
        return 127, "", str(exc)


def inspect_mount(directory: Path) -> dict[str, Any]:
    result: dict[str, Any] = {
        "target": str(directory.resolve()),
        "source": None,
        "filesystem_type": None,
        "mount_options": None,
        "findmnt_available": shutil.which("findmnt") is not None,
        "lsblk_available": shutil.which("lsblk") is not None,
        "block_device_chain": [],
        "physical_nvme_verified": False,
        "classification": "unverified",
    }

    if result["findmnt_available"]:
        code, stdout, error = run_command([
            "findmnt", "--json", "--target", str(directory.resolve()),
            "--output", "TARGET,SOURCE,FSTYPE,OPTIONS",
        ])
        result["findmnt_error"] = error or None
        if code == 0 and stdout:
            try:
                filesystems = json.loads(stdout).get("filesystems", [])
                if filesystems:
                    mount = filesystems[0]
                    result["mount_target"] = mount.get("target")
                    result["source"] = mount.get("source")
                    result["filesystem_type"] = mount.get("fstype")
                    result["mount_options"] = mount.get("options")
            except (ValueError, TypeError, AttributeError):
                result["findmnt_parse_error"] = True

    block_devices: list[dict[str, Any]] = []
    if result["lsblk_available"]:
        code, stdout, error = run_command([
            "lsblk", "--json", "--paths",
            "--output", "NAME,PATH,TYPE,PKNAME,TRAN,ROTA,MODEL",
        ])
        result["lsblk_error"] = error or None
        if code == 0 and stdout:
            try:
                block_devices = json.loads(stdout).get("blockdevices", [])
            except (ValueError, TypeError, AttributeError):
                result["lsblk_parse_error"] = True

    by_name: dict[str, dict[str, Any]] = {}
    by_path: dict[str, dict[str, Any]] = {}

    def index_devices(devices: list[dict[str, Any]]) -> None:
        for device in devices:
            name = device.get("name")
            path = device.get("path")
            if name:
                by_name[str(name)] = device
            if path:
                by_path[str(path)] = device
            index_devices(device.get("children") or [])

    index_devices(block_devices)
    source = result.get("source")
    source_path = os.path.realpath(source) if isinstance(source, str) and source.startswith("/dev/") else source
    device = by_path.get(str(source)) or by_path.get(str(source_path))
    if device is None and isinstance(source_path, str) and source_path.startswith("/dev/"):
        device = by_name.get(source_path.rsplit("/", 1)[-1])

    visited: set[str] = set()
    while device is not None:
        name = str(device.get("name") or "")
        if name in visited:
            break
        visited.add(name)
        result["block_device_chain"].append({
            "name": name,
            "path": device.get("path"),
            "type": device.get("type"),
            "parent": device.get("pkname"),
            "transport": device.get("tran"),
            "rotational": device.get("rota"),
            "model": device.get("model"),
        })
        parent = device.get("pkname")
        device = by_name.get(str(parent)) if parent else None

    for item in result["block_device_chain"]:
        if item["type"] == "disk" and (
            str(item["name"]).lower().startswith("nvme")
            or str(item["transport"]).lower() == "nvme"
        ):
            result["physical_nvme_verified"] = True
            result["classification"] = "nvme-block-device-visible"
            break

    if not result["physical_nvme_verified"]:
        fstype = str(result.get("filesystem_type") or "").lower()
        source_text = str(result.get("source") or "").lower()
        if fstype in ("overlay", "tmpfs", "aufs") or source_text in ("overlay", "tmpfs"):
            result["classification"] = "virtual-or-memory-filesystem"
        elif result["source"] and not result["source"].startswith("/dev/"):
            result["classification"] = "filesystem-source-not-a-visible-block-device"
        else:
            result["classification"] = "physical-device-not-resolved"
    return result


def run_file_probe(directory: Path, total_bytes: int = 16 * 1024 * 1024) -> dict[str, Any]:
    if total_bytes <= 0 or total_bytes % (1024 * 1024):
        raise ValueError("total_bytes must be a positive multiple of 1 MiB")
    chunk = bytes((index * 31 + 7) & 0xFF for index in range(1024 * 1024))
    digest = hashlib.sha256()
    write_seconds = 0.0
    fsync_seconds = 0.0
    read_seconds = 0.0

    with tempfile.NamedTemporaryFile(
        mode="w+b",
        prefix="matrixflow-kv-io-probe-",
        suffix=".bin",
        dir=directory,
        delete=True,
    ) as handle:
        started = time.perf_counter()
        remaining = total_bytes
        while remaining:
            block = chunk if remaining >= len(chunk) else chunk[:remaining]
            written = handle.write(block)
            if written != len(block):
                raise OSError("short write during filesystem probe")
            digest.update(block)
            remaining -= written
        handle.flush()
        write_seconds = time.perf_counter() - started

        started = time.perf_counter()
        os.fsync(handle.fileno())
        fsync_seconds = time.perf_counter() - started
        expected_sha256 = digest.hexdigest()

        handle.seek(0)
        read_digest = hashlib.sha256()
        bytes_read = 0
        started = time.perf_counter()
        while True:
            block = handle.read(1024 * 1024)
            if not block:
                break
            read_digest.update(block)
            bytes_read += len(block)
        read_seconds = time.perf_counter() - started
        actual_sha256 = read_digest.hexdigest()
        file_size = os.fstat(handle.fileno()).st_size

    exact = bytes_read == total_bytes and actual_sha256 == expected_sha256
    if not exact:
        raise RuntimeError("filesystem probe readback was not byte-exact")

    mib = total_bytes / (1024 * 1024)
    return {
        "io_mode": "buffered_regular_file_write_read_fsync",
        "bytes_written": total_bytes,
        "bytes_read": bytes_read,
        "file_size_bytes": file_size,
        "sha256": actual_sha256,
        "byte_exact": exact,
        "write_seconds": write_seconds,
        "fsync_seconds": fsync_seconds,
        "read_seconds": read_seconds,
        "write_mib_per_second": mib / max(write_seconds, 1e-12),
        "read_mib_per_second": mib / max(read_seconds, 1e-12),
        "note": (
            "diagnostic throughput only; read data may be served from the OS page cache; "
            "buffered I/O is not a direct-I/O or device-level benchmark"
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path(tempfile.gettempdir()))
    parser.add_argument("--size-mib", type=int, default=16)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        directory = args.directory.resolve()
        if not directory.is_dir():
            raise ValueError(f"directory does not exist: {directory}")
        report = {
            "directory": str(directory),
            "mount": inspect_mount(directory),
            "filesystem_probe": run_file_probe(directory, args.size_mib * 1024 * 1024),
            "limitations": [
                "the runner may expose an overlay or virtual filesystem rather than a physical block device",
                "no physical NVMe claim is made unless the NVMe block device is visible in the resolved mount chain",
                "buffered reads may be served by the operating-system page cache",
                "this probe does not use O_DIRECT, fio, queue-depth sweeps or sustained-load testing",
            ],
        }
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"KV filesystem device probe failed: {exc}", file=__import__("sys").stderr)
        return 2
    rendered = json.dumps(report, indent=2, sort_keys=True)
    if args.output:
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

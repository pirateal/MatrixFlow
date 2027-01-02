#!/usr/bin/env python3
"""Build a deterministic, minimal newc initramfs for MatrixFlow KVM guests."""
from __future__ import annotations

import argparse
import os
import stat
import time
from pathlib import Path, PurePosixPath

MAGIC = b"070701"
EPOCH = 0
DEFAULT_DIRS = ("bin", "dev", "etc", "proc", "root", "run", "sys", "tmp")


def align4(data: bytes) -> bytes:
    return data + (b"\0" * ((-len(data)) % 4))


def newc_entry(name: str, mode: int, data: bytes, ino: int) -> bytes:
    encoded = name.encode("utf-8") + b"\0"
    fields = (
        ino, mode, 0, 0, 1, EPOCH, len(data),
        0, 0, 0, 0, len(encoded), 0,
    )
    header = MAGIC + b"".join(f"{field:08x}".encode("ascii") for field in fields)
    return align4(header + encoded) + align4(data)


def build_archive(busybox: Path, init_script: Path) -> bytes:
    if not busybox.is_file() or not os.access(busybox, os.X_OK):
        raise ValueError("busybox must be an executable static BusyBox binary")
    if not init_script.is_file():
        raise ValueError("init script does not exist")

    entries: list[tuple[str, int, bytes]] = []
    for directory in DEFAULT_DIRS:
        entries.append((directory, stat.S_IFDIR | 0o755, b""))
    entries.extend((
        ("bin/busybox", stat.S_IFREG | 0o755, busybox.read_bytes()),
        ("init", stat.S_IFREG | 0o755, init_script.read_bytes()),
    ))
    # Keep the image independent of a host chroot; applets resolve via argv[0].
    for applet in ("cat", "ip", "mount", "sed", "sh", "tail", "tr"):
        entries.append((f"bin/{applet}", stat.S_IFLNK | 0o777, b"busybox"))

    output = bytearray()
    for ino, (name, mode, data) in enumerate(sorted(entries), start=1):
        output.extend(newc_entry(name, mode, data, ino))
    output.extend(newc_entry("TRAILER!!!", 0, b"", len(entries) + 1))
    return bytes(output)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--busybox", required=True, type=Path)
    parser.add_argument("--init", default=Path(__file__).with_name("init"))
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    archive = build_archive(args.busybox, args.init)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_bytes(archive)
    temporary.replace(args.output)
    print(f"MATRIXFLOW_INITRAMFS_BUILT bytes={len(archive)} sha256={__import__('hashlib').sha256(archive).hexdigest()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

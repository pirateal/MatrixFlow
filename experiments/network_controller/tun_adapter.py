#!/usr/bin/env python3
"""Minimal Linux TUN adapter for the MatrixFlow MVTCP prototype.

The adapter only owns the file descriptor. Addressing, routes and privileges
remain explicit deployment responsibilities; no routes are changed implicitly.
"""
from __future__ import annotations

import fcntl
import os
import struct
import sys

TUNSETIFF = 0x400454CA
IFF_TUN = 0x0001
IFF_NO_PI = 0x1000
IFNAMSIZ = 16
DEFAULT_MTU = 1400


class TunError(RuntimeError):
    """TUN device setup or packet I/O failed."""


class LinuxTun:
    def __init__(self, name: str = "mvtun%d", mtu: int = DEFAULT_MTU,
                 device_path: str = "/dev/net/tun"):
        if sys.platform != "linux":
            raise TunError("Linux TUN is supported only on Linux")
        if not isinstance(name, str) or not name or len(name.encode()) >= IFNAMSIZ:
            raise ValueError("interface name must be 1..15 UTF-8 bytes")
        if not isinstance(mtu, int) or not 576 <= mtu <= 65535:
            raise ValueError("MTU must be between 576 and 65535")
        self.name = name
        self.mtu = mtu
        self._fd: int | None = None

        fd = os.open(device_path, os.O_RDWR | getattr(os, "O_CLOEXEC", 0))
        try:
            request = bytearray(struct.pack("16sH", name.encode(), IFF_TUN | IFF_NO_PI))
            fcntl.ioctl(fd, TUNSETIFF, request, True)
            actual_name = bytes(request[:IFNAMSIZ]).split(b"\0", 1)[0].decode("ascii")
            if not actual_name:
                raise TunError("kernel returned an empty TUN interface name")
            self.name = actual_name
            self._fd = fd
        except Exception:
            os.close(fd)
            raise

    @property
    def fd(self) -> int:
        if self._fd is None:
            raise TunError("TUN device is closed")
        return self._fd

    def read_packet(self, max_bytes: int = 65535) -> bytes:
        if not isinstance(max_bytes, int) or max_bytes < 20:
            raise ValueError("max_bytes must be at least 20")
        packet = os.read(self.fd, max_bytes)
        if not packet:
            raise TunError("TUN device returned an empty packet")
        return packet

    def write_packet(self, packet: bytes) -> None:
        if not isinstance(packet, bytes) or not packet:
            raise ValueError("packet must be non-empty bytes")
        written = os.write(self.fd, packet)
        if written != len(packet):
            raise TunError(f"short TUN write: {written}/{len(packet)} bytes")

    def close(self) -> None:
        if self._fd is not None:
            fd, self._fd = self._fd, None
            os.close(fd)

    def __enter__(self) -> "LinuxTun":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

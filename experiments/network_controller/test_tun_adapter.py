#!/usr/bin/env python3
"""Unit tests for Linux TUN adapter setup and packet I/O."""
from __future__ import annotations

import os
import struct
import unittest
from unittest import mock

import tun_adapter


class LinuxTunTests(unittest.TestCase):
    @mock.patch("tun_adapter.fcntl.ioctl")
    @mock.patch("tun_adapter.os.open", return_value=41)
    @mock.patch("tun_adapter.os.close")
    def test_opens_tun_without_packet_information_header(self, close_mock, open_mock, ioctl_mock):
        with mock.patch.object(tun_adapter.sys, "platform", "linux"):
            tun = tun_adapter.LinuxTun("mf-test", 1400)
        self.assertEqual(tun.name, "mf-test")
        self.assertEqual(tun.fd, 41)
        request = ioctl_mock.call_args.args[2]
        name, flags = struct.unpack("16sH", request)
        self.assertEqual(name.split(b"\0", 1)[0], b"mf-test")
        self.assertEqual(flags, tun_adapter.IFF_TUN | tun_adapter.IFF_NO_PI)
        tun.close()
        close_mock.assert_called_once_with(41)

    @mock.patch("tun_adapter.fcntl.ioctl", side_effect=OSError("ioctl failed"))
    @mock.patch("tun_adapter.os.close")
    @mock.patch("tun_adapter.os.open", return_value=42)
    def test_closes_descriptor_when_kernel_setup_fails(self, open_mock, close_mock, ioctl_mock):
        with mock.patch.object(tun_adapter.sys, "platform", "linux"):
            with self.assertRaises(OSError):
                tun_adapter.LinuxTun("mf-test")
        close_mock.assert_called_once_with(42)

    @mock.patch("tun_adapter.os.read", return_value=b"ipv4-packet")
    def test_reads_packet_bytes_unchanged(self, read_mock):
        tun = object.__new__(tun_adapter.LinuxTun)
        tun._fd = 43
        self.assertEqual(tun.read_packet(), b"ipv4-packet")
        read_mock.assert_called_once_with(43, 65535)

    @mock.patch("tun_adapter.os.write", side_effect=lambda fd, data: len(data))
    def test_writes_packet_bytes_unchanged(self, write_mock):
        tun = object.__new__(tun_adapter.LinuxTun)
        tun._fd = 44
        tun.write_packet(b"packet")
        write_mock.assert_called_once_with(44, b"packet")

    def test_rejects_invalid_interface_and_mtu(self):
        with mock.patch.object(tun_adapter.sys, "platform", "linux"):
            with self.assertRaises(ValueError):
                tun_adapter.LinuxTun("interface-name-too-long")
            with self.assertRaises(ValueError):
                tun_adapter.LinuxTun("mf0", 500)

    def test_rejects_non_linux_platform(self):
        with mock.patch.object(tun_adapter.sys, "platform", "win32"):
            with self.assertRaises(tun_adapter.TunError):
                tun_adapter.LinuxTun("mf0")

    def test_closed_descriptor_cannot_be_used(self):
        tun = object.__new__(tun_adapter.LinuxTun)
        tun._fd = None
        with self.assertRaises(tun_adapter.TunError):
            _ = tun.fd


if __name__ == "__main__":
    unittest.main(verbosity=2)

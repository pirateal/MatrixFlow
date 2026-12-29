#!/usr/bin/env python3
import ipaddress
import socket
import struct
import unittest

import nat_path_diagnostics as nat


def response_for(address="203.0.113.77", port=54321, transaction=b"0123456789ab",
                 attribute_type=0x0020):
    ip = ipaddress.ip_address(address)
    if ip.version != 4:
        family = 0x02
        addr = ip.packed
    else:
        family = 0x01
        addr = ip.packed
    if attribute_type == 0x0020:
        value = (b"\x00" + bytes([family]) +
                 struct.pack("!H", port ^ ((nat.STUN_MAGIC >> 16) & 0xffff)) +
                 bytes(addr[i] ^ nat.STUN_COOKIE[i] for i in range(4)))
    else:
        value = b"\x00" + bytes([family]) + struct.pack("!H", port) + addr
    attribute = struct.pack("!HH", attribute_type, len(value)) + value
    header = struct.pack("!HH", 0x0101, len(attribute)) + nat.STUN_COOKIE + transaction
    return header + attribute


class NatPathDiagnosticsTests(unittest.TestCase):
    def test_parse_xor_mapped_ipv4(self):
        tx = b"0123456789ab"
        parsed = nat.parse_stun_binding_response(response_for(transaction=tx), tx)
        self.assertEqual(parsed.address, "203.0.113.77")
        self.assertEqual(parsed.port, 54321)
        self.assertEqual(parsed.source, "xor-mapped")

    def test_parse_legacy_mapped_ipv4(self):
        tx = b"0123456789ab"
        parsed = nat.parse_stun_binding_response(
            response_for(transaction=tx, attribute_type=0x0001), tx)
        self.assertEqual(parsed.address, "203.0.113.77")
        self.assertEqual(parsed.port, 54321)
        self.assertEqual(parsed.source, "mapped")

    def test_reject_wrong_transaction(self):
        with self.assertRaisesRegex(nat.StunError, "transaction ID mismatch"):
            nat.parse_stun_binding_response(
                response_for(transaction=b"aaaaaaaaaaaa"), b"bbbbbbbbbbbb")

    def test_reject_non_binding_response(self):
        data = bytearray(response_for())
        data[1] = 0x02
        with self.assertRaisesRegex(nat.StunError, "Binding Success"):
            nat.parse_stun_binding_response(bytes(data), b"0123456789ab")

    def test_reject_truncated_packet(self):
        with self.assertRaisesRegex(nat.StunError, "truncated"):
            nat.parse_stun_binding_response(b"short", b"0123456789ab")

    def test_classifies_private_and_shared_address_ranges(self):
        self.assertEqual(nat._classify_local("192.168.1.20"), "private_lan")
        self.assertEqual(nat._classify_local("100.64.1.20"),
                         "carrier_grade_nat_shared_space")
        self.assertEqual(nat._classify_local("127.0.0.1"), "loopback")
        self.assertEqual(nat._classify_local("0.0.0.0"), "unspecified")
        self.assertEqual(nat._classify_local("8.8.8.8"), "global")


if __name__ == "__main__":
    unittest.main(verbosity=2)

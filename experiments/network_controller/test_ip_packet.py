#!/usr/bin/env python3
"""Deterministic MVTCP packet envelope and route-policy tests."""
import ipaddress
import unittest

from ip_packet import (Packet, PacketError, OverlayRouter, decode_packet, encode_packet,\n                        decode_packet_batch, encode_packet_batch)


class MVTCPPacketTests(unittest.TestCase):
    def test_packet_batch_round_trip_preserves_each_mvt1_frame(self):
        packets = [
            Packet(ipaddress.ip_address("10.240.0.1"), ipaddress.ip_address("10.240.0.2"),
                   6, 32, index + 1, bytes([index]) * (index + 3))
            for index in range(3)
        ]
        frames = [encode_packet(packet) for packet in packets]
        batch = encode_packet_batch(frames)
        decoded_frames = decode_packet_batch(batch)
        self.assertEqual(decoded_frames, tuple(frames))
        self.assertEqual([decode_packet(frame) for frame in decoded_frames], packets)

    def test_packet_batch_rejects_truncation_count_and_trailing_bytes(self):
        frame = encode_packet(Packet(
            ipaddress.ip_address("10.0.0.1"), ipaddress.ip_address("10.0.0.2"),
            17, 8, 90, b"batch"
        ))
        batch = encode_packet_batch([frame])
        with self.assertRaisesRegex(PacketError, "truncated"):
            decode_packet_batch(batch[:-1])
        with self.assertRaisesRegex(PacketError, "count"):
            decode_packet_batch(batch[:4] + b"\\x00\\x00")
        with self.assertRaisesRegex(PacketError, "trailing"):
            decode_packet_batch(batch + b"x")

    def test_packet_batch_enforces_packet_count_and_size(self):
        frame = encode_packet(Packet(
            ipaddress.ip_address("10.0.0.1"), ipaddress.ip_address("10.0.0.2"),
            17, 8, 91, b"x"
        ))
        with self.assertRaisesRegex(PacketError, "count"):
            encode_packet_batch([frame] * 33)
        with self.assertRaisesRegex(PacketError, "configured limit"):
            encode_packet_batch([frame], max_batch_bytes=8)

    def test_ipv4_packet_round_trip_is_byte_exact(self):
        packet = Packet(ipaddress.ip_address("10.240.0.10"),
                        ipaddress.ip_address("10.240.0.11"),
                        6, 32, 0x123456789, b"TCP-like synthetic payload")
        frame = encode_packet(packet)
        self.assertEqual(decode_packet(frame), packet)

    def test_ipv6_packet_round_trip_is_byte_exact(self):
        packet = Packet(ipaddress.ip_address("fd42:240::10"),
                        ipaddress.ip_address("fd42:240::11"),
                        17, 64, 7, bytes(range(256)))
        self.assertEqual(decode_packet(encode_packet(packet)), packet)

    def test_checksum_corruption_is_rejected(self):
        frame = bytearray(encode_packet(Packet(
            ipaddress.ip_address("10.0.0.1"),
            ipaddress.ip_address("10.0.0.2"), 1, 8, 1, b"ping"
        )))
        frame[-DIGEST_OFFSET] ^= 1
        with self.assertRaisesRegex(PacketError, "checksum"):
            decode_packet(bytes(frame))

    def test_truncation_and_length_mismatch_are_rejected(self):
        frame = encode_packet(Packet(
            ipaddress.ip_address("10.0.0.1"),
            ipaddress.ip_address("10.0.0.2"), 17, 8, 2, b"udp"
        ))
        with self.assertRaises(PacketError):
            decode_packet(frame[:-1])
        with self.assertRaises(PacketError):
            decode_packet(frame + b"x")

    def test_payload_limit_is_enforced(self):
        packet = Packet(ipaddress.ip_address("10.0.0.1"),
                        ipaddress.ip_address("10.0.0.2"), 17, 8, 3, b"12345")
        with self.assertRaisesRegex(PacketError, "limit"):
            encode_packet(packet, max_packet_bytes=4)

    def test_longest_prefix_route_selects_destination_node(self):
        router = OverlayRouter()
        router.bind_node("node-a", ["10.240.0.10/32"])
        router.bind_node("node-b", ["10.240.0.0/24"])
        router.bind_node("gateway", ["10.241.0.0/16"])
        router.add_route("10.240.0.0/16", "gateway")
        router.add_route("10.240.0.11/32", "node-b")
        packet = Packet(ipaddress.ip_address("10.240.0.10"),
                        ipaddress.ip_address("10.240.0.11"), 6, 32, 4, b"")
        self.assertEqual(router.route("node-a", packet), "node-b")

    def test_source_spoofing_is_rejected(self):
        router = OverlayRouter()
        router.bind_node("node-a", ["10.240.0.10/32"])
        router.bind_node("node-b", ["10.240.0.11/32"])
        router.add_route("10.240.0.11/32", "node-b")
        spoofed = Packet(ipaddress.ip_address("10.240.0.99"),
                         ipaddress.ip_address("10.240.0.11"), 6, 32, 5, b"")
        with self.assertRaisesRegex(PacketError, "source address"):
            router.route("node-a", spoofed)

    def test_unknown_destination_and_exhausted_hop_limit_are_rejected(self):
        router = OverlayRouter()
        router.bind_node("node-a", ["10.240.0.10/32"])
        router.bind_node("node-b", ["10.240.0.11/32"])
        router.add_route("10.240.0.11/32", "node-b")
        unknown = Packet(ipaddress.ip_address("10.240.0.10"),
                         ipaddress.ip_address("10.242.0.1"), 6, 32, 6, b"")
        with self.assertRaisesRegex(PacketError, "no route"):
            router.route("node-a", unknown)
        exhausted = Packet(ipaddress.ip_address("10.240.0.10"),
                           ipaddress.ip_address("10.240.0.11"), 6, 1, 7, b"")
        with self.assertRaisesRegex(PacketError, "hop limit"):
            router.route("node-a", exhausted)

    def test_duplicate_route_is_rejected(self):
        router = OverlayRouter()
        router.bind_node("node-a", ["10.240.0.10/32"])
        router.bind_node("node-b", ["10.240.0.11/32"])
        router.add_route("10.240.0.11/32", "node-b")
        with self.assertRaisesRegex(PacketError, "duplicate"):
            router.add_route("10.240.0.11/32", "node-b")


# SHA-256 trailer starts 32 bytes from the end.
DIGEST_OFFSET = 32


if __name__ == "__main__":
    unittest.main(verbosity=2)

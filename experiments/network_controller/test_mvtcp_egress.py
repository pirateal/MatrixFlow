from __future__ import annotations

import ipaddress
import unittest

from mvtcp_egress import egress_packet_allowed, tcp_ports


ALICE = "10.240.0.1"
BOB = "10.240.0.2"
EGRESS = "1.1.1.1"
PORT = 443


def make_ipv4_tcp(source: str, destination: str, source_port: int, destination_port: int) -> bytes:
    ip_header = bytearray(20)
    ip_header[0] = 0x45
    ip_header[2:4] = (40).to_bytes(2, "big")
    ip_header[8] = 64
    ip_header[9] = 6
    ip_header[12:16] = ipaddress.IPv4Address(source).packed
    ip_header[16:20] = ipaddress.IPv4Address(destination).packed
    tcp_header = bytearray(20)
    tcp_header[0:2] = source_port.to_bytes(2, "big")
    tcp_header[2:4] = destination_port.to_bytes(2, "big")
    tcp_header[12] = 0x50
    return bytes(ip_header + tcp_header)


class EgressPacketPolicyTests(unittest.TestCase):
    def allows(self, role: str, direction: str, raw: bytes) -> bool:
        source = ipaddress.IPv4Address(raw[12:16])
        destination = ipaddress.IPv4Address(raw[16:20])
        return egress_packet_allowed(
            role=role,
            direction=direction,
            source=source,
            destination=destination,
            protocol=raw[9],
            raw_packet=raw,
            local_ip=ALICE if role == "client" else BOB,
            peer_ip=BOB if role == "client" else ALICE,
            egress_ip=EGRESS,
            egress_port=PORT,
        )

    def test_client_tun_only_allows_alice_to_single_egress_ip_port(self):
        allowed = make_ipv4_tcp(ALICE, EGRESS, 51000, PORT)
        self.assertTrue(self.allows("client", "tun", allowed))

    def test_gateway_relay_only_allows_alice_to_single_egress_ip_port(self):
        allowed = make_ipv4_tcp(ALICE, EGRESS, 51000, PORT)
        self.assertTrue(self.allows("echo", "relay", allowed))

    def test_gateway_tun_only_allows_egress_reply_to_alice(self):
        allowed = make_ipv4_tcp(EGRESS, ALICE, PORT, 51000)
        self.assertTrue(self.allows("echo", "tun", allowed))

    def test_client_relay_only_allows_egress_reply_to_alice(self):
        allowed = make_ipv4_tcp(EGRESS, ALICE, PORT, 51000)
        self.assertTrue(self.allows("client", "relay", allowed))

    def test_rejects_wrong_egress_destination(self):
        self.assertFalse(self.allows("client", "tun", make_ipv4_tcp(ALICE, "8.8.8.8", 51000, PORT)))

    def test_rejects_wrong_tcp_port(self):
        self.assertFalse(self.allows("client", "tun", make_ipv4_tcp(ALICE, EGRESS, 51000, 80)))

    def test_rejects_source_ip_spoofing(self):
        self.assertFalse(self.allows("echo", "relay", make_ipv4_tcp("10.240.9.9", EGRESS, 51000, PORT)))

    def test_rejects_reply_with_unapproved_source_port(self):
        self.assertFalse(self.allows("client", "relay", make_ipv4_tcp(EGRESS, ALICE, 80, 51000)))

    def test_rejects_udp(self):
        packet = bytearray(make_ipv4_tcp(ALICE, EGRESS, 51000, PORT))
        packet[9] = 17
        self.assertFalse(self.allows("client", "tun", bytes(packet)))

    def test_rejects_malformed_tcp_header(self):
        self.assertIsNone(tcp_ports(b"\x45" + b"\x00" * 20))


    def test_rejects_header_address_mismatch(self):
        packet = make_ipv4_tcp("10.240.0.1", EGRESS, 51000, PORT)
        self.assertFalse(egress_packet_allowed(
            role="client", direction="tun",
            source="10.240.0.9", destination=EGRESS,
            protocol=6, raw_packet=packet,
            local_ip=ALICE, peer_ip=BOB, egress_ip=EGRESS, egress_port=PORT,
        ))

    def test_rejects_fragmented_ipv4_packet(self):
        packet = bytearray(make_ipv4_tcp(ALICE, EGRESS, 51000, PORT))
        packet[6:8] = (0x2000).to_bytes(2, "big")  # More fragments flag
        self.assertFalse(self.allows("client", "tun", bytes(packet)))

    def test_rejects_invalid_total_length(self):
        packet = bytearray(make_ipv4_tcp(ALICE, EGRESS, 51000, PORT))
        packet[2:4] = (39).to_bytes(2, "big")
        self.assertFalse(self.allows("client", "tun", bytes(packet)))

    def test_rejects_wrong_role_or_direction(self):
        packet = make_ipv4_tcp(ALICE, EGRESS, 51000, PORT)
        self.assertFalse(self.allows("gateway", "tun", packet))
        self.assertFalse(self.allows("client", "unknown", packet))


if __name__ == "__main__":
    unittest.main()

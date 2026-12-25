#!/usr/bin/env python3
"""End-to-end MVT1 packet frame transport over the existing MFC1 relay."""
from __future__ import annotations

import ipaddress
import threading
import unittest

from agent import NetworkAgent
from controller import ControllerState, NetworkControllerServer
from ip_packet import Packet, OverlayRouter, decode_packet, encode_packet

ALICE_TOKEN = "alice-token-for-mvtcp-relay-test-012345"
BOB_TOKEN = "bob-token-for-mvtcp-relay-test-012345"


class MVTCPRelayIntegrationTest(unittest.TestCase):
    def test_virtual_ip_packet_crosses_reverse_relay_byte_exact(self):
        users = {
            "alice": {"token": ALICE_TOKEN, "allow": ["bob"]},
            "bob": {"token": BOB_TOKEN, "allow": ["alice"]},
        }
        state = ControllerState(users, max_payload_bytes=32 * 1024)
        server = NetworkControllerServer(("127.0.0.1", 0), state)
        thread = threading.Thread(
            target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
        )
        thread.start()
        url = f"http://127.0.0.1:{server.server_address[1]}"
        alice = NetworkAgent(url, "alice", ALICE_TOKEN)
        bob = NetworkAgent(url, "bob", BOB_TOKEN)
        try:
            alice.connect()
            bob.connect()

            router = OverlayRouter()
            router.bind_node("alice", ["10.240.0.10/32"])
            router.bind_node("bob", ["10.240.0.11/32"])
            router.add_route("10.240.0.11/32", "bob")

            packet = Packet(
                source=ipaddress.ip_address("10.240.0.10"),
                destination=ipaddress.ip_address("10.240.0.11"),
                protocol=6,
                hop_limit=32,
                packet_id=0x4D5654435031,
                payload=bytes((i * 29 + 7) & 0xFF for i in range(4096)),
            )
            self.assertEqual(router.route("alice", packet), "bob")
            mvt1_frame = encode_packet(packet)

            result = alice.send(
                "bob", mvt1_frame, "application/vnd.matrixflow.mvt1",
                message_id="mvtcp-packet-0001",
            )
            self.assertTrue(result.get("queued"), result)

            incoming = bob.receive(5)
            self.assertIsNotNone(incoming)
            metadata, received_frame = incoming
            self.assertEqual(metadata["from"], "alice")
            self.assertEqual(metadata["to"], "bob")
            self.assertEqual(metadata["content_type"], "application/vnd.matrixflow.mvt1")
            self.assertEqual(received_frame, mvt1_frame)
            self.assertEqual(decode_packet(received_frame), packet)
            bob.acknowledge(metadata["message_id"])
            self.assertEqual(state.total_acknowledged, 1)
        finally:
            alice.close()
            bob.close()
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)


if __name__ == "__main__":
    unittest.main(verbosity=2)

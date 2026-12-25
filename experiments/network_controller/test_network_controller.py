#!/usr/bin/env python3
"""Local HTTP integration tests for the MatrixFlow Network Controller."""
from __future__ import annotations

import hashlib
import http.client
import json
import threading
import unittest

from agent import NetworkAgent
from controller import ControllerState, NetworkControllerServer
from protocol import MAGIC, FrameError, decode_frame, encode_frame


ALICE_TOKEN = "alice-token-for-local-network-controller-test"
BOB_TOKEN = "bob-token-for-local-network-controller-test"
CAROL_TOKEN = "carol-token-for-local-network-controller-test"


class NetworkControllerIntegrationTest(unittest.TestCase):
    def setUp(self):
        users = {
            "alice": {"token": ALICE_TOKEN, "allow": ["bob"]},
            "bob": {"token": BOB_TOKEN, "allow": ["alice"]},
            "carol": {"token": CAROL_TOKEN, "allow": []},
        }
        state = ControllerState(users, max_payload_bytes=32 * 1024, max_queue_depth=2)
        self.server = NetworkControllerServer(("127.0.0.1", 0), state)
        self.thread = threading.Thread(
            target=self.server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
        )
        self.thread.start()
        self.port = self.server.server_address[1]

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)

    def request(self, token: str, method: str, path: str,
                body: bytes | None = None,
                content_type: str = "application/json"):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        headers = {"Authorization": f"Bearer {token}"}
        if body is not None:
            headers["Content-Type"] = content_type
            headers["Content-Length"] = str(len(body))
        conn.request(method, path, body=body, headers=headers)
        response = conn.getresponse()
        raw = response.read()
        status = response.status
        conn.close()
        return status, raw

    def connect(self, token: str):
        body = json.dumps({"agent_name": "integration-test-agent"}).encode()
        status, raw = self.request(token, "POST", "/v1/connect", body)
        self.assertEqual(status, 200, raw)
        return json.loads(raw)

    def send(self, token: str, sender: str, recipient: str,
             message_id: str, payload: bytes):
        frame = encode_frame({
            "version": 1,
            "message_id": message_id,
            "from": sender,
            "to": recipient,
            "content_type": "application/octet-stream",
        }, payload, 32 * 1024)
        return self.request(
            token, "POST", "/v1/send-binary", frame,
            "application/vnd.matrixflow.frame",
        )

    def test_two_users_exchange_binary_payload_and_acknowledge(self):
        self.connect(ALICE_TOKEN)
        bob_connection = self.connect(BOB_TOKEN)
        self.assertEqual(bob_connection["protocol"], "MFC1")

        payload = bytes((i * 73 + 19) & 0xFF for i in range(16 * 1024))
        status, raw = self.send(ALICE_TOKEN, "alice", "bob", "msg-0001", payload)
        self.assertEqual(status, 202, raw)
        self.assertTrue(json.loads(raw)["queued"])

        status, frame = self.request(
            BOB_TOKEN, "GET", "/v1/poll-binary?wait=0", None
        )
        self.assertEqual(status, 200)
        metadata, received = decode_frame(frame, 32 * 1024)
        self.assertEqual(metadata["from"], "alice")
        self.assertEqual(metadata["to"], "bob")
        self.assertEqual(metadata["message_id"], "msg-0001")
        self.assertEqual(metadata["sequence"], 1)
        self.assertEqual(received, payload)
        self.assertEqual(metadata["sha256"], hashlib.sha256(payload).hexdigest())

        # At-least-once: until the recipient ACKs, polling returns the same frame.
        status, redelivered = self.request(
            BOB_TOKEN, "GET", "/v1/poll-binary?wait=0", None
        )
        self.assertEqual(status, 200)
        self.assertEqual(redelivered, frame)

        ack = json.dumps({"message_id": "msg-0001"}).encode()
        status, raw = self.request(BOB_TOKEN, "POST", "/v1/ack", ack)
        self.assertEqual(status, 200, raw)
        self.assertTrue(json.loads(raw)["ok"])

        status, raw = self.request(
            BOB_TOKEN, "GET", "/v1/poll-binary?wait=0", None
        )
        self.assertEqual(status, 204)
        self.assertEqual(raw, b"")

    def test_real_agent_send_receive_and_ack(self):
        url = f"http://127.0.0.1:{self.port}"
        alice = NetworkAgent(url, "alice", ALICE_TOKEN)
        bob = NetworkAgent(url, "bob", BOB_TOKEN)
        try:
            alice.connect()
            bob.connect()
            result = alice.send(
                "bob", b"MatrixFlow agent round trip",
                "text/plain; charset=utf-8", message_id="agent-message-1",
            )
            self.assertTrue(result["queued"])

            received = bob.receive(0)
            self.assertIsNotNone(received)
            metadata, payload = received
            self.assertEqual(metadata["from"], "alice")
            self.assertEqual(metadata["message_id"], "agent-message-1")
            self.assertEqual(payload, b"MatrixFlow agent round trip")
            bob.acknowledge(metadata["message_id"])
            self.assertIsNone(bob.receive(0))
        finally:
            alice.close()
            bob.close()

    def test_duplicate_send_is_idempotent(self):
        self.connect(ALICE_TOKEN)
        self.connect(BOB_TOKEN)
        payload = b"repeat-safe"
        status, first = self.send(ALICE_TOKEN, "alice", "bob", "msg-repeat", payload)
        self.assertEqual(status, 202)
        status, second = self.send(ALICE_TOKEN, "alice", "bob", "msg-repeat", payload)
        self.assertEqual(status, 200)
        self.assertTrue(json.loads(second)["duplicate"])
        status, frame = self.request(
            BOB_TOKEN, "GET", "/v1/poll-binary?wait=0", None
        )
        self.assertEqual(status, 200)
        metadata, received = decode_frame(frame, 32 * 1024)
        self.assertEqual(metadata["message_id"], "msg-repeat")
        self.assertEqual(received, payload)

    def test_acl_blocks_unapproved_user_route(self):
        self.connect(ALICE_TOKEN)
        self.connect(CAROL_TOKEN)
        status, raw = self.send(ALICE_TOKEN, "alice", "carol", "msg-blocked", b"no")
        self.assertEqual(status, 403)
        self.assertEqual(json.loads(raw)["error"], "recipient_not_allowed")

    def test_sender_identity_cannot_be_spoofed(self):
        self.connect(ALICE_TOKEN)
        self.connect(BOB_TOKEN)
        frame = encode_frame({
            "version": 1,
            "message_id": "msg-spoof",
            "from": "bob",
            "to": "alice",
            "content_type": "text/plain",
        }, b"spoof", 32 * 1024)
        status, raw = self.request(
            ALICE_TOKEN, "POST", "/v1/send-binary", frame,
            "application/vnd.matrixflow.frame",
        )
        self.assertEqual(status, 403)
        self.assertEqual(json.loads(raw)["error"], "sender_identity_mismatch")

    def test_bad_checksum_is_rejected(self):
        self.connect(ALICE_TOKEN)
        self.connect(BOB_TOKEN)
        valid = encode_frame({
            "version": 1,
            "message_id": "msg-corrupt",
            "from": "alice",
            "to": "bob",
            "content_type": "application/octet-stream",
        }, b"integrity-check", 32 * 1024)
        corrupt = valid[:-1] + bytes([valid[-1] ^ 0x01])
        status, raw = self.request(
            ALICE_TOKEN, "POST", "/v1/send-binary", corrupt,
            "application/vnd.matrixflow.frame",
        )
        self.assertEqual(status, 400)
        self.assertIn("checksum", json.loads(raw)["error"])

    def test_unauthenticated_request_is_rejected(self):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        conn.request("GET", "/v1/status")
        response = conn.getresponse()
        raw = response.read()
        conn.close()
        self.assertEqual(response.status, 401)
        self.assertEqual(json.loads(raw)["error"], "unauthorized")

    def test_recipient_queue_is_bounded(self):
        self.connect(ALICE_TOKEN)
        self.connect(BOB_TOKEN)
        status, _ = self.send(ALICE_TOKEN, "alice", "bob", "msg-q1", b"one")
        self.assertEqual(status, 202)
        status, raw = self.send(ALICE_TOKEN, "alice", "bob", "msg-q2", b"two")
        self.assertEqual(status, 202)
        status, raw = self.send(ALICE_TOKEN, "alice", "bob", "msg-q3", b"three")
        self.assertEqual(status, 429)
        self.assertEqual(json.loads(raw)["error"], "recipient_queue_full")


class FrameCodecUnitTest(unittest.TestCase):
    def test_frame_round_trip_is_lossless(self):
        payload = bytes(range(256)) * 8
        frame = encode_frame({
            "message_id": "codec-001",
            "from": "alice",
            "to": "bob",
            "content_type": "application/octet-stream",
        }, payload)
        metadata, decoded = decode_frame(frame)
        self.assertEqual(decoded, payload)
        self.assertEqual(metadata["message_id"], "codec-001")
        self.assertEqual(metadata["payload_bytes"], len(payload))

    def test_frame_truncation_is_detected(self):
        frame = encode_frame({"message_id": "codec-002"}, b"payload")
        with self.assertRaises(FrameError):
            decode_frame(frame[:-1])


if __name__ == "__main__":
    unittest.main(verbosity=2)

#!/usr/bin/env python3
"""Local HTTP integration tests for the MatrixFlow Network Controller."""
from __future__ import annotations

import hashlib
import http.client
import json
import threading
import time
import unittest
from unittest import mock

from agent import NetworkAgent
from controller import ControllerState, NetworkControllerServer
from protocol import MAGIC, FrameError, decode_frame, encode_frame


ALICE_TOKEN = "alice-token-for-local-network-controller-test"
BOB_TOKEN = "bob-token-for-local-network-controller-test"
CAROL_TOKEN = "carol-token-for-local-network-controller-test"


class NetworkControllerIntegrationTest(unittest.TestCase):
    def setUp(self):
        users = {
            "alice": {"token": ALICE_TOKEN, "allow": ["bob"], "admin": True},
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

        # A lost ACK response may cause the client to retry; the retry is safe.
        status, raw = self.request(BOB_TOKEN, "POST", "/v1/ack", ack)
        self.assertEqual(status, 200, raw)
        self.assertTrue(json.loads(raw)["duplicate"])

        status, raw = self.request(
            BOB_TOKEN, "GET", "/v1/poll-binary?wait=0", None
        )
        self.assertEqual(status, 204)
        self.assertEqual(raw, b"")

    def test_agent_retries_transient_cloudflare_530(self):
        class FakeResponse:
            def __init__(self, status, raw=b""):
                self.status = status
                self.raw = raw
                self.will_close = False

            def read(self, _limit=None):
                return self.raw

        class FakeConnection:
            def __init__(self):
                self.timeout = 30.0
                self.sock = None
                self.responses = [
                    FakeResponse(530, b"<html>Cloudflare transient edge error</html>"),
                    FakeResponse(503, b"temporary unavailable"),
                    FakeResponse(200, b'{"ok":true}'),
                ]
                self.request_count = 0
                self.close_count = 0

            def request(self, *_args, **_kwargs):
                self.request_count += 1

            def getresponse(self):
                return self.responses.pop(0)

            def close(self):
                self.close_count += 1
                self.sock = None

        agent = NetworkAgent(f"http://127.0.0.1:{self.port}", "alice", ALICE_TOKEN)
        fake = FakeConnection()
        agent.connection = fake
        try:
            with mock.patch("agent.time.sleep") as sleep:
                status, raw = agent.request("POST", "/v1/connect", b"{}")
            self.assertEqual(status, 200)
            self.assertEqual(json.loads(raw), {"ok": True})
            self.assertEqual(fake.request_count, 3)
            self.assertEqual(fake.close_count, 2)
            self.assertEqual(sleep.call_count, 2)
        finally:
            agent.close()

    def test_invalid_json_error_includes_bounded_response_preview(self):
        with self.assertRaisesRegex(RuntimeError, "HTTP 530.*Cloudflare transient"):
            NetworkAgent.parse_json(530, b"<html>Cloudflare transient edge error</html>")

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

    def test_poll_acknowledges_previous_message_and_returns_next(self):
        alice = NetworkAgent(f"http://127.0.0.1:{self.port}", "alice", ALICE_TOKEN)
        bob = NetworkAgent(f"http://127.0.0.1:{self.port}", "bob", BOB_TOKEN)
        try:
            alice.connect()
            bob.connect()
            first = alice.send("bob", b"first", message_id="inline-ack-1")
            second = alice.send("bob", b"second", message_id="inline-ack-2")
            self.assertTrue(first["queued"])
            self.assertTrue(second["queued"])

            first_received = bob.receive(0)
            self.assertIsNotNone(first_received)
            first_metadata, first_payload = first_received
            self.assertEqual(first_metadata["message_id"], "inline-ack-1")
            self.assertEqual(first_payload, b"first")

            # The next poll ACKs the previous frame and fetches the next one
            # in a single HTTP request.
            second_received = bob.receive(0, acknowledge_id=first_metadata["message_id"])
            self.assertIsNotNone(second_received)
            second_metadata, second_payload = second_received
            self.assertEqual(second_metadata["message_id"], "inline-ack-2")
            self.assertEqual(second_payload, b"second")
            bob.acknowledge(second_metadata["message_id"])
            self.assertEqual(self.server.state.total_acknowledged, 2)
        finally:
            alice.close()
            bob.close()

    def test_http11_connection_is_reused_across_agent_requests(self):
        agent = NetworkAgent(f"http://127.0.0.1:{self.port}", "alice", ALICE_TOKEN)
        try:
            agent.connect("keepalive-test")
            connection_socket = agent.connection.sock
            self.assertIsNotNone(connection_socket)
            status = agent.status()
            self.assertEqual(status["user_id"], "alice")
            self.assertIs(agent.connection.sock, connection_socket)
            agent.receive(0)
            self.assertIs(agent.connection.sock, connection_socket)
        finally:
            agent.close()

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

    def test_cluster_report_is_admin_only(self):
        self.connect(ALICE_TOKEN)
        self.connect(BOB_TOKEN)
        status, raw = self.request(ALICE_TOKEN, "GET", "/v1/cluster-report")
        self.assertEqual(status, 200, raw)
        report = json.loads(raw)
        self.assertEqual(report["user_count"], 3)
        self.assertEqual(report["total_queued"], 0)
        status, raw = self.request(BOB_TOKEN, "GET", "/v1/cluster-report")
        self.assertEqual(status, 403, raw)
        self.assertEqual(json.loads(raw)["error"], "admin_identity_required")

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


class EightWorkerMeshIntegrationTest(unittest.TestCase):
    def test_all_eight_agents_send_and_receive_from_every_peer(self):
        worker_ids = [f"worker-{i}" for i in range(8)]
        tokens = {
            worker_id: f"local-mesh-token-for-{worker_id}-0123456789"
            for worker_id in worker_ids
        }
        users = {
            worker_id: {
                "token": tokens[worker_id],
                "allow": [peer for peer in worker_ids if peer != worker_id],
                "admin": worker_id == "worker-0",
            }
            for worker_id in worker_ids
        }
        state = ControllerState(users, max_payload_bytes=32 * 1024, max_queue_depth=16)
        server = NetworkControllerServer(("127.0.0.1", 0), state)
        server_thread = threading.Thread(
            target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
        )
        server_thread.start()
        agents = {
            worker_id: NetworkAgent(
                f"http://127.0.0.1:{server.server_address[1]}",
                worker_id, tokens[worker_id], timeout=10,
            )
            for worker_id in worker_ids
        }
        failures = []
        barrier = threading.Barrier(8)

        def expected_payload(sender: str, recipient: str) -> bytes:
            digest = hashlib.sha256(f"{sender}|{recipient}|mesh-selftest".encode()).digest()
            return digest * 8

        def run_agent(worker_id: str):
            agent = agents[worker_id]
            peers = [peer for peer in worker_ids if peer != worker_id]
            try:
                barrier.wait(timeout=5)
                for peer in peers:
                    message_id = f"mesh-{worker_id}-to-{peer}"
                    result = agent.send(
                        peer, expected_payload(worker_id, peer),
                        "application/octet-stream", message_id=message_id,
                    )
                    if result.get("queued") is not True:
                        raise AssertionError(f"message not queued: {result}")

                received = set()
                deadline = time.monotonic() + 20
                while len(received) < 7 and time.monotonic() < deadline:
                    incoming = agent.receive(3)
                    if incoming is None:
                        continue
                    metadata, payload = incoming
                    sender = metadata.get("from")
                    if (sender not in peers
                            or metadata.get("to") != worker_id
                            or metadata.get("message_id") != f"mesh-{sender}-to-{worker_id}"
                            or payload != expected_payload(sender, worker_id)):
                        raise AssertionError(f"invalid peer frame: {metadata}")
                    agent.acknowledge(metadata["message_id"])
                    received.add(sender)
                if received != set(peers):
                    raise TimeoutError(f"{worker_id} missing peers: {sorted(set(peers)-received)}")
            except Exception as exc:
                failures.append((worker_id, repr(exc)))
            finally:
                agent.close()

        try:
            for agent in agents.values():
                agent.connect(agent.user_id)
            threads = [
                threading.Thread(target=run_agent, args=(worker_id,), daemon=True)
                for worker_id in worker_ids
            ]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(timeout=30)
            self.assertFalse(any(thread.is_alive() for thread in threads), "mesh test timed out")
            self.assertEqual(failures, [])
            self.assertEqual(state.total_queued, 56)
            self.assertEqual(state.total_acknowledged, 56)
            self.assertTrue(all(
                not user["queue"] and user["inflight"] is None
                for user in state.users.values()
            ))
            report = state.cluster_report()
            self.assertEqual(report["user_count"], 8)
            self.assertEqual(report["total_queued"], 56)
            self.assertEqual(report["total_acknowledged"], 56)
            print(json.dumps({
                "EIGHT_WORKER_MESH": "PASS",
                "WORKERS": 8,
                "DIRECTED_MESSAGES": state.total_queued,
                "ACKNOWLEDGED": state.total_acknowledged,
                "BIDIRECTIONAL_PEERS_PER_WORKER": 7,
            }, indent=2))
        finally:
            for agent in agents.values():
                agent.close()
            server.shutdown()
            server.server_close()
            server_thread.join(timeout=2)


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

import tempfile
import threading
import unittest
from pathlib import Path
from urllib.error import HTTPError
from unittest.mock import patch

import encrypted_token_relay as relay


class EncryptedTokenRelayTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.directory = Path(self.temp.name)
        (self.directory / "AGENT-01.enc").write_bytes(b"A" * relay.CIPHERTEXT_BYTES)
        self.server = relay.create_server("127.0.0.1", 0, self.directory)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        host, port = self.server.server_address
        self.url = f"http://{host}:{port}"

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)
        self.temp.cleanup()

    def test_fetches_only_encrypted_agent_payload(self):
        output = self.directory / "out" / "agent.enc"
        result = relay.fetch_token(self.url, "AGENT-01", output, timeout=3)
        self.assertEqual(result.read_bytes(), b"A" * relay.CIPHERTEXT_BYTES)
        self.assertEqual(result.stat().st_mode & 0o777, 0o600)

    def test_unknown_agent_is_rejected(self):
        with self.assertRaises(ValueError):
            relay.fetch_token(self.url, "ADMIN", self.directory / "bad.enc", timeout=1)

    def test_wrong_sized_ciphertext_is_not_served(self):
        (self.directory / "AGENT-01.enc").write_bytes(b"short")
        with self.assertRaises(TimeoutError):
            relay.fetch_token(self.url, "AGENT-01", self.directory / "bad.enc", timeout=1)

    def test_health_endpoint(self):
        import urllib.request
        with patch.object(relay, "emit_event") as emit:
            with urllib.request.urlopen(self.url + "/health", timeout=2) as response:
                self.assertEqual(response.read(), b"ready\n")
        emit.assert_called_once_with(
            "TOKEN_RELAY_REQUEST", "127.0.0.1", "/health", 200
        )

    def test_token_request_logs_agent_and_peer_without_payload(self):
        import urllib.request
        with patch.object(relay, "emit_event") as emit:
            request = urllib.request.Request(self.url + "/v1/tokens/AGENT-01")
            with urllib.request.urlopen(request, timeout=2) as response:
                payload = response.read()
        self.assertEqual(len(payload), relay.CIPHERTEXT_BYTES)
        emit.assert_called_once_with(
            "TOKEN_RELAY_REQUEST", "127.0.0.1", "/v1/tokens/AGENT-01", 200
        )


if __name__ == "__main__":
    unittest.main()

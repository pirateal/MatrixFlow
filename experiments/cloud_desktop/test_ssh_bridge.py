from __future__ import annotations

import unittest

from ssh_websocket_bridge import is_authorized
from ssh_bridge_client import build_websocket_url


class SSHBridgeTests(unittest.TestCase):
    def test_bearer_authorization(self) -> None:
        token = "a" * 48
        self.assertTrue(is_authorized(f"Bearer {token}", token))
        self.assertFalse(is_authorized("Bearer wrong", token))
        self.assertFalse(is_authorized(None, token))
        self.assertFalse(is_authorized(f"Bearer {token}extra", token))

    def test_bridge_requires_nonempty_token(self) -> None:
        self.assertFalse(is_authorized("Bearer ", ""))

    def test_https_desktop_url_becomes_wss_endpoint(self) -> None:
        self.assertEqual(
            build_websocket_url("https://example.trycloudflare.com/"),
            "wss://example.trycloudflare.com/ssh/",
        )

    def test_http_is_supported_for_local_testing(self) -> None:
        self.assertEqual(
            build_websocket_url("http://localhost:8080"),
            "ws://localhost:8080/ssh/",
        )

    def test_invalid_base_url_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            build_websocket_url("file:///tmp/desktop")


if __name__ == "__main__":
    unittest.main()

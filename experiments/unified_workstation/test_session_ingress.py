from __future__ import annotations

import unittest
from urllib.parse import parse_qs, urlsplit

from session_ingress import build_access_url


class SessionIngressTests(unittest.TestCase):
    def test_access_url_is_one_click_https_and_uses_session_grant(self):
        token = "a" * 48
        url = build_access_url("https://demo.example.test", token)
        parsed = urlsplit(url)
        self.assertEqual(parsed.scheme, "https")
        self.assertEqual(parsed.netloc, "demo.example.test")
        self.assertEqual(parse_qs(parsed.query), {"access": [token]})
        self.assertIsNone(parsed.username)
        self.assertIsNone(parsed.password)

    def test_access_url_rejects_http_invalid_token_and_embedded_credentials(self):
        cases = (
            ("http://demo.example.test", "a" * 48),
            ("https://demo.example.test", "short"),
            ("https://demo.example.test", "g" * 48),
            ("https://user:pass@demo.example.test", "a" * 48),
        )
        for endpoint, token in cases:
            with self.subTest(endpoint=endpoint, token=token):
                with self.assertRaises(ValueError):
                    build_access_url(endpoint, token)


if __name__ == "__main__":
    unittest.main()

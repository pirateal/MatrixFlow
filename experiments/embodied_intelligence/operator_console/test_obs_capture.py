import unittest

from obs_capture import obs_authentication, validate_obs_url


class OBSCaptureTests(unittest.TestCase):
    def test_authentication_is_deterministic_and_password_sensitive(self):
        first = obs_authentication("secret", "salt", "challenge")
        self.assertEqual(first, obs_authentication("secret", "salt", "challenge"))
        self.assertNotEqual(first, obs_authentication("wrong", "salt", "challenge"))

    def test_only_local_websocket_urls_are_accepted(self):
        self.assertEqual(
            validate_obs_url("ws://127.0.0.1:4455"),
            "ws://127.0.0.1:4455",
        )
        for value in (
            "wss://127.0.0.1:4455",
            "ws://example.com:4455",
            "ws://127.0.0.1:4455/private",
            "ws://user:pass@127.0.0.1:4455",
        ):
            with self.subTest(value=value), self.assertRaises(ValueError):
                validate_obs_url(value)


if __name__ == "__main__":
    unittest.main()

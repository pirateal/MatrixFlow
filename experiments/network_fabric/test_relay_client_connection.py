import socket
import unittest
from unittest.mock import patch

import relay_client


class FakeConnection:
    failures_remaining = 0
    instances = []

    def __init__(self, *args, **kwargs):
        self.closed = False
        self.connect_calls = 0
        self.__class__.instances.append(self)

    def connect(self):
        self.connect_calls += 1
        if self.__class__.failures_remaining:
            self.__class__.failures_remaining -= 1
            raise socket.gaierror(-2, "temporary name resolution failure")

    def close(self):
        self.closed = True


class ConnectionSetupRetryTests(unittest.TestCase):
    def setUp(self):
        FakeConnection.failures_remaining = 0
        FakeConnection.instances = []

    def test_retries_transient_dns_then_connects(self):
        FakeConnection.failures_remaining = 2
        with (
            patch.object(relay_client.http.client, "HTTPSConnection", FakeConnection),
            patch.object(relay_client.ssl, "create_default_context", return_value=object()),
            patch.object(relay_client.time, "sleep") as sleep,
        ):
            connection, elapsed, retry_count, retry_wait = (
                relay_client.open_https_connection("example.trycloudflare.com", 443)
            )

        self.assertEqual(retry_count, 2)
        self.assertAlmostEqual(retry_wait, 2.0)
        self.assertGreaterEqual(elapsed, 0.0)
        self.assertEqual(sleep.call_count, 2)
        self.assertTrue(FakeConnection.instances[0].closed)
        self.assertTrue(FakeConnection.instances[1].closed)
        self.assertFalse(connection.closed)

    def test_exhausted_retries_raise_connection_error(self):
        FakeConnection.failures_remaining = 10
        with (
            patch.object(relay_client.http.client, "HTTPSConnection", FakeConnection),
            patch.object(relay_client.ssl, "create_default_context", return_value=object()),
            patch.object(relay_client.time, "sleep"),
        ):
            with self.assertRaisesRegex(ConnectionError, "after 3 attempts"):
                relay_client.open_https_connection(
                    "not-yet-resolved.trycloudflare.com", 443, max_attempts=3
                )

    def test_tls_errors_fail_without_retry(self):
        import ssl

        with (
            patch.object(relay_client.http.client, "HTTPSConnection", FakeConnection),
            patch.object(relay_client.ssl, "create_default_context", return_value=object()),
            patch.object(
                FakeConnection,
                "connect",
                side_effect=ssl.SSLError("certificate verification failed"),
            ),
            patch.object(relay_client.time, "sleep") as sleep,
        ):
            with self.assertRaises(ssl.SSLError):
                relay_client.open_https_connection("example.trycloudflare.com", 443)

        sleep.assert_not_called()


if __name__ == "__main__":
    unittest.main(verbosity=2)

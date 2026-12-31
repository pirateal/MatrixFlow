"""End-to-end tests for authenticated witness HTTP API."""
import threading
import tempfile
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from controller_witness import WitnessAuthority
from witness_client import WitnessClient
from witness_service import make_handler


SECRET = "test-secret-that-is-at-least-thirty-two-bytes"


class WitnessServiceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        authority = WitnessAuthority(str(Path(self.tmp.name) / "authority.sqlite3"))
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(authority, SECRET))
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.url = "http://127.0.0.1:%d" % self.server.server_port
        self.client = WitnessClient(self.url, SECRET)

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)
        self.tmp.cleanup()

    def test_claim_validate_renew_and_status(self):
        lease = self.client.claim("primary-x64", 30)
        self.assertTrue(self.client.validate("primary-x64", lease["epoch"], lease["lease_token"]))
        renewed = self.client.renew("primary-x64", lease["epoch"], lease["lease_token"], 30)
        self.assertGreater(renewed["expires_at"], lease["expires_at"])
        self.assertEqual(self.client.status()["owner_id"], "primary-x64")

    def test_standby_cannot_claim_live_primary_lease(self):
        self.client.claim("primary-x64", 30)
        with self.assertRaisesRegex(PermissionError, "CONTROLLER_LEASE_HELD"):
            self.client.claim("standby-arm64", 30)

    def test_wrong_secret_is_rejected(self):
        request = Request(self.url + "/v1/status", headers={"Authorization": "Bearer wrong"})
        with self.assertRaises(HTTPError) as caught:
            urlopen(request, timeout=2)
        self.assertEqual(caught.exception.code, 401)

    def test_unavailable_witness_fails_closed(self):
        self.server.shutdown()
        self.server.server_close()
        with self.assertRaisesRegex(RuntimeError, "WITNESS_UNAVAILABLE"):
            self.client.validate("primary-x64", 1, "x" * 32)
        with self.assertRaisesRegex(RuntimeError, "WITNESS_UNAVAILABLE"):
            self.client.status()

    def test_non_local_http_witness_url_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "WITNESS_URL_MUST_USE_HTTPS"):
            WitnessClient("http://witness.example:8790", SECRET)


if __name__ == "__main__":
    unittest.main()

"""Tests for the fail-closed controller lease gate."""
import threading
import tempfile
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path

from controller_fencing import ControllerLeaseGuard
from controller_witness import WitnessAuthority
from witness_client import WitnessClient
from witness_service import make_handler


SECRET = "test-secret-that-is-at-least-thirty-two-bytes"


class ControllerFencingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.authority = WitnessAuthority(str(Path(self.tmp.name) / "witness.sqlite3"))
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(self.authority, SECRET))
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        self.client = WitnessClient(self.url, SECRET)

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)
        self.tmp.cleanup()

    def test_current_owner_is_allowed(self):
        lease = self.client.claim("pool-x64", 30)
        guard = ControllerLeaseGuard(self.client, "pool-x64", lease["epoch"], lease["lease_token"])
        self.assertIsNone(guard.require())

    def test_promoted_standby_fences_old_controller(self):
        old = self.client.claim("pool-x64", 5)
        # Force expiry to keep the test deterministic and avoid sleeping.
        import sqlite3
        with sqlite3.connect(self.authority.db_path) as db:
            db.execute("UPDATE controller_authority SET expires_at=0 WHERE singleton=1")
        new = self.client.claim("pool-arm64", 30)
        self.assertGreater(new["epoch"], old["epoch"])
        old_guard = ControllerLeaseGuard(self.client, "pool-x64", old["epoch"], old["lease_token"])
        with self.assertRaisesRegex(PermissionError, "CONTROLLER_LEASE_FENCED"):
            old_guard.require()
        new_guard = ControllerLeaseGuard(self.client, "pool-arm64", new["epoch"], new["lease_token"])
        self.assertIsNone(new_guard.require())

    def test_unavailable_witness_fails_closed(self):
        lease = self.client.claim("pool-x64", 30)
        guard = ControllerLeaseGuard(self.client, "pool-x64", lease["epoch"], lease["lease_token"])
        self.server.shutdown()
        self.server.server_close()
        with self.assertRaisesRegex(RuntimeError, "WITNESS_UNAVAILABLE"):
            guard.require()


if __name__ == "__main__":
    unittest.main()

"""Controller witness admission guard tests for Matrix BBS."""
import unittest

from bbs import BBS


class FakeWitness:
    def __init__(self, result=True, error=None):
        self.result = result
        self.error = error
        self.calls = []

    def validate(self, owner_id, epoch, token):
        self.calls.append((owner_id, epoch, token))
        if self.error:
            raise self.error
        return self.result


class ControllerWriteGuardTests(unittest.TestCase):
    def make_app(self, witness=None, required=True):
        return BBS(":memory:", witness, "runner-x64-01", 7, "lease-secret", required)

    def test_valid_owner_can_enter_write_path(self):
        witness = FakeWitness(True)
        app = self.make_app(witness)
        app.authorize_controller_write("POST", "/api/v1/tasks")
        self.assertEqual(witness.calls, [("runner-x64-01", 7, "lease-secret")])

    def test_stale_owner_is_rejected(self):
        app = self.make_app(FakeWitness(False))
        with self.assertRaisesRegex(PermissionError, "CONTROLLER_LEASE_FENCED"):
            app.authorize_controller_write("POST", "/api/v1/tasks")

    def test_unavailable_witness_fails_closed(self):
        app = self.make_app(FakeWitness(error=RuntimeError("offline")))
        with self.assertRaisesRegex(PermissionError, "WITNESS_UNAVAILABLE"):
            app.authorize_controller_write("POST", "/api/v1/tasks")

    def test_missing_configuration_fails_closed(self):
        app = BBS(":memory:", require_witness=True)
        with self.assertRaisesRegex(PermissionError, "CONTROLLER_AUTHORITY_REQUIRED"):
            app.authorize_controller_write("POST", "/api/v1/tasks")

    def test_reads_do_not_require_controller_lease(self):
        witness = FakeWitness(False)
        app = self.make_app(witness)
        app.authorize_controller_write("GET", "/api/v1/tasks")
        self.assertEqual(witness.calls, [])

    def test_legacy_mode_remains_compatible_when_not_required(self):
        app = BBS(":memory:")
        app.authorize_controller_write("POST", "/api/v1/tasks")

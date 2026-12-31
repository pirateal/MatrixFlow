"""Tests for exclusive controller ownership and stale-epoch fencing."""
import sqlite3
import tempfile
import unittest
from pathlib import Path

from controller_witness import WitnessAuthority


class ControllerWitnessTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = str(Path(self.tmp.name) / "witness" / "authority.sqlite3")
        self.witness = WitnessAuthority(self.path)

    def tearDown(self):
        self.tmp.cleanup()

    def test_only_one_controller_can_hold_unexpired_lease(self):
        primary = self.witness.claim("controller-x64", lease_seconds=30)
        with self.assertRaisesRegex(PermissionError, "CONTROLLER_LEASE_HELD"):
            self.witness.claim("controller-arm64", lease_seconds=30)
        self.assertTrue(self.witness.validate(
            primary["owner_id"], primary["epoch"], primary["lease_token"]))

    def test_expired_lease_can_be_taken_over_with_higher_epoch(self):
        old = self.witness.claim("controller-x64", lease_seconds=30)
        with sqlite3.connect(self.path) as db:
            db.execute("UPDATE controller_authority SET expires_at=0 WHERE singleton=1")
        new = self.witness.claim("controller-arm64", lease_seconds=30)
        self.assertGreater(new["epoch"], old["epoch"])
        self.assertFalse(self.witness.validate(
            old["owner_id"], old["epoch"], old["lease_token"]))
        self.assertTrue(self.witness.validate(
            new["owner_id"], new["epoch"], new["lease_token"]))

    def test_old_owner_cannot_renew_after_takeover(self):
        old = self.witness.claim("controller-x64", lease_seconds=30)
        with sqlite3.connect(self.path) as db:
            db.execute("UPDATE controller_authority SET expires_at=0 WHERE singleton=1")
        new = self.witness.claim("controller-arm64", lease_seconds=30)
        with self.assertRaisesRegex(PermissionError, "CONTROLLER_LEASE_FENCED"):
            self.witness.renew(old["owner_id"], old["epoch"], old["lease_token"])
        self.assertTrue(self.witness.validate(
            new["owner_id"], new["epoch"], new["lease_token"]))

    def test_wrong_token_and_epoch_are_rejected(self):
        lease = self.witness.claim("controller-x64")
        self.assertFalse(self.witness.validate(
            lease["owner_id"], lease["epoch"], "wrong-token"))
        self.assertFalse(self.witness.validate(
            lease["owner_id"], lease["epoch"] + 1, lease["lease_token"]))

    def test_same_controller_must_not_mint_a_second_lease(self):
        self.witness.claim("controller-x64", lease_seconds=30)
        with self.assertRaisesRegex(PermissionError, "CONTROLLER_ALREADY_OWNS_LEASE"):
            self.witness.claim("controller-x64", lease_seconds=30)

    def test_epoch_is_monotonic_across_multiple_takeovers(self):
        first = self.witness.claim("controller-x64")
        epochs = [first["epoch"]]
        for owner in ("controller-arm64", "controller-x64", "controller-arm64"):
            with sqlite3.connect(self.path) as db:
                db.execute("UPDATE controller_authority SET expires_at=0 WHERE singleton=1")
            epochs.append(self.witness.claim(owner)["epoch"])
        self.assertEqual(epochs, sorted(set(epochs)))


if __name__ == "__main__":
    unittest.main()

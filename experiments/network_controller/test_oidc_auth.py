#!/usr/bin/env python3
"""Offline tests for audience-bound MatrixFlow GitHub OIDC identities."""
from __future__ import annotations

import json
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

import jwt
from cryptography.hazmat.primitives.asymmetric import rsa

from auth import GitHubOIDCVerifier
from controller import ControllerState, load_config


class StaticJWKClient:
    def __init__(self, key):
        self.key = key

    def get_signing_key_from_jwt(self, _token):
        return SimpleNamespace(key=self.key)


class OIDCIdentityTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.private = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        cls.public = cls.private.public_key()
        cls.workflow_ref = (
            "pirateal/MatrixFlow/.github/workflows/"
            "matrixflow-network-controller-two-user.yml@"
            "refs/heads/cache-aware-matrixflow-lab"
        )
        cls.verifier = GitHubOIDCVerifier(
            "pirateal/MatrixFlow",
            "929329678",
            "refs/heads/cache-aware-matrixflow-lab",
            cls.workflow_ref,
            "123456789",
            jwks_client=StaticJWKClient(cls.public),
        )

    def claims(self, **changes):
        now = int(time.time())
        values = {
            "iss": GitHubOIDCVerifier.ISSUER,
            "aud": "mfc-user-alice",
            "iat": now - 5,
            "nbf": now - 5,
            "exp": now + 300,
            "repository": "pirateal/MatrixFlow",
            "repository_id": "929329678",
            "ref": "refs/heads/cache-aware-matrixflow-lab",
            "run_id": "123456789",
            "workflow_ref": self.workflow_ref,
            "runner_environment": "github-hosted",
            "event_name": "push",
        }
        values.update(changes)
        return values

    def sign(self, key=None, **changes):
        return jwt.encode(
            self.claims(**changes),
            key or self.private,
            algorithm="RS256",
            headers={"kid": "mfc-test"},
        )

    def test_accepts_matching_user_audience_and_job_identity(self):
        token = self.sign()
        self.assertTrue(self.verifier.validate(token, "mfc-user-alice"))
        state = ControllerState(
            {
                "alice": {"audience": "mfc-user-alice", "allow": ["bob"]},
                "bob": {"audience": "mfc-user-bob", "allow": ["alice"]},
            },
            oidc_verifier=self.verifier,
        )
        self.assertEqual(state.authenticate(f"Bearer {token}"), "alice")

    def test_accepts_new_run_only_when_verifier_is_explicitly_unpinned(self):
        verifier = GitHubOIDCVerifier(
            "pirateal/MatrixFlow",
            "929329678",
            "refs/heads/cache-aware-matrixflow-lab",
            self.workflow_ref,
            None,
            jwks_client=StaticJWKClient(self.public),
        )
        token = self.sign(run_id="987654321")
        self.assertTrue(verifier.validate(token, "mfc-user-alice"))
        self.assertFalse(verifier.validate(
            self.sign(workflow_ref="other/workflow", run_id="987654322"),
            "mfc-user-alice",
        ))
        self.assertFalse(verifier.validate(
            self.sign(ref="refs/heads/untrusted", run_id="987654323"),
            "mfc-user-alice",
        ))

    def test_config_requires_explicit_any_run_for_persistent_oidc(self):
        oidc = {
            "repository": "pirateal/MatrixFlow",
            "repository_id": "929329678",
            "ref": "refs/heads/cache-aware-matrixflow-lab",
            "workflow_ref": self.workflow_ref,
        }
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "controller.json"
            config = {
                "users": {
                    "worker": {"audience": "mfc-user-worker", "allow": []}
                },
                "oidc": dict(oidc),
            }
            path.write_text(json.dumps(config), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "allow_any_run=true"):
                load_config(str(path))

            config["oidc"]["allow_any_run"] = True
            path.write_text(json.dumps(config), encoding="utf-8")
            _users, _limits, verifier = load_config(str(path))
            self.assertIsNotNone(verifier)
            self.assertIsNone(verifier.run_id)

            config["oidc"]["run_id"] = "123456789"
            path.write_text(json.dumps(config), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "not both"):
                load_config(str(path))

    def test_rejects_wrong_user_audience(self):
        self.assertFalse(self.verifier.validate(self.sign(), "mfc-user-bob"))

    def test_rejects_wrong_repository_run_or_workflow(self):
        self.assertFalse(self.verifier.validate(
            self.sign(repository="other/repo"), "mfc-user-alice"
        ))
        self.assertFalse(self.verifier.validate(
            self.sign(run_id="999"), "mfc-user-alice"
        ))
        self.assertFalse(self.verifier.validate(
            self.sign(workflow_ref="other/workflow"), "mfc-user-alice"
        ))

    def test_rejects_bad_signature_and_malformed_token(self):
        other = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        self.assertFalse(self.verifier.validate(
            self.sign(key=other), "mfc-user-alice"
        ))
        self.assertFalse(self.verifier.validate("not-a-jwt", "mfc-user-alice"))


if __name__ == "__main__":
    unittest.main(verbosity=2)

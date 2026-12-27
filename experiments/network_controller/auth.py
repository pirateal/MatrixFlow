#!/usr/bin/env python3
"""Fail-closed GitHub Actions OIDC authentication for MFC user identities."""
from __future__ import annotations

ISSUER = "https://token.actions.githubusercontent.com"
JWKS_URL = "https://token.actions.githubusercontent.com/.well-known/jwks"


class GitHubOIDCVerifier:
    """Validate a job-scoped GitHub Actions JWT against one user audience."""

    ISSUER = ISSUER
    JWKS_URL = JWKS_URL

    def __init__(
        self,
        repository: str,
        repository_id: str,
        ref: str,
        workflow_ref: str,
        run_id: str | None,
        jwks_client=None,
    ) -> None:
        try:
            import jwt
        except ImportError as exc:
            raise RuntimeError("PyJWT[crypto] is required for GitHub OIDC authentication") from exc
        self.jwt = jwt
        self.repository = repository
        self.repository_id = str(repository_id)
        self.ref = ref
        self.workflow_ref = workflow_ref
        self.run_id = str(run_id) if run_id is not None else None
        self.jwks_client = jwks_client or jwt.PyJWKClient(JWKS_URL)

    def validate(self, token: str, audience: str) -> bool:
        if not isinstance(token, str) or token.count(".") != 2:
            return False
        if not isinstance(audience, str) or not audience.startswith("mfc-user-"):
            return False
        try:
            key = self.jwks_client.get_signing_key_from_jwt(token).key
            claims = self.jwt.decode(
                token,
                key,
                algorithms=["RS256"],
                audience=audience,
                issuer=ISSUER,
                leeway=30,
                options={"require": ["exp", "iat", "nbf", "iss", "aud"]},
            )
        except Exception:
            return False
        return (
            claims.get("repository") == self.repository
            and str(claims.get("repository_id", "")) == self.repository_id
            and claims.get("ref") == self.ref
            and str(claims.get("run_id", "")).isdigit()
            and (self.run_id is None or str(claims.get("run_id", "")) == self.run_id)
            and claims.get("workflow_ref") == self.workflow_ref
            and claims.get("runner_environment") == "github-hosted"
            and claims.get("event_name") in ("push", "workflow_dispatch")
        )

"""Strict GitHub Actions OIDC validation for ephemeral MatrixFlow workers."""
import os
from functools import lru_cache

import jwt
from jwt import PyJWKClient


ISSUER = "https://token.actions.githubusercontent.com"
JWKS_URL = ISSUER + "/.well-known/jwks"


class GitHubOIDCError(ValueError):
    """Raised when a GitHub Actions token is not trusted for this controller run."""


@lru_cache(maxsize=1)
def _jwks_client():
    return PyJWKClient(JWKS_URL, cache_keys=True)


def validate_github_actions_token(token, worker_id):
    """Verify signature, audience and exact repository/run/workflow/worker identity."""
    if not isinstance(token, str) or not 100 <= len(token) <= 8192:
        raise GitHubOIDCError("GitHub Actions OIDC token length is invalid")
    if not isinstance(worker_id, str) or not worker_id:
        raise GitHubOIDCError("worker identity is invalid")

    allowed = {
        item.strip()
        for item in os.getenv("MATRIXFLOW_GITHUB_OIDC_ALLOWED_WORKERS", "").split(",")
        if item.strip()
    }
    if not allowed or worker_id not in allowed:
        raise GitHubOIDCError("worker identity is not allowed for this ephemeral controller")

    audience_prefix = os.getenv(
        "MATRIXFLOW_GITHUB_OIDC_AUDIENCE_PREFIX",
        "matrixflow-service-desktop-mesh-v1:",
    )
    audience = audience_prefix + worker_id
    try:
        signing_key = _jwks_client().get_signing_key_from_jwt(token)
        claims = jwt.decode(
            token,
            signing_key.key,
            algorithms=["RS256"],
            audience=audience,
            issuer=ISSUER,
            leeway=30,
            options={"require": ["exp", "iat", "nbf", "iss", "aud", "sub"]},
        )
    except Exception as exc:
        raise GitHubOIDCError("GitHub Actions OIDC signature or standard claims were rejected") from exc

    expected = {
        "repository": os.getenv("MATRIXFLOW_GITHUB_OIDC_REPOSITORY", ""),
        "repository_id": os.getenv("MATRIXFLOW_GITHUB_OIDC_REPOSITORY_ID", ""),
        "ref": os.getenv("MATRIXFLOW_GITHUB_OIDC_REF", ""),
        "workflow_ref": os.getenv("MATRIXFLOW_GITHUB_OIDC_WORKFLOW_REF", ""),
        "run_id": os.getenv("MATRIXFLOW_GITHUB_OIDC_RUN_ID", ""),
        "run_attempt": os.getenv("MATRIXFLOW_GITHUB_OIDC_RUN_ATTEMPT", ""),
        "runner_environment": os.getenv("MATRIXFLOW_GITHUB_OIDC_RUNNER_ENVIRONMENT", "github-hosted"),
    }
    for claim, expected_value in expected.items():
        if expected_value and str(claims.get(claim, "")) != expected_value:
            raise GitHubOIDCError("GitHub Actions OIDC " + claim + " claim does not match this run")

    if claims.get("event_name") not in ("push", "workflow_dispatch"):
        raise GitHubOIDCError("GitHub Actions event is not allowed")
    if claims.get("repository_visibility") != "public":
        raise GitHubOIDCError("unexpected repository visibility for this CI workflow")
    if not claims.get("sub"):
        raise GitHubOIDCError("GitHub Actions OIDC subject is missing")
    return claims

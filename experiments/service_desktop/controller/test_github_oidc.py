import os

import pytest

import github_oidc


class FakeSigningKey:
    key = object()


class FakeJwkClient:
    def get_signing_key_from_jwt(self, token):
        assert token == "x." + ("a" * 180) + ".y"
        return FakeSigningKey()


def configure_expected_run(monkeypatch):
    values = {
        "MATRIXFLOW_GITHUB_OIDC_ALLOWED_WORKERS": "ci-x86_64,ci-aarch64",
        "MATRIXFLOW_GITHUB_OIDC_AUDIENCE_PREFIX": "matrixflow-service-desktop-mesh-v1:",
        "MATRIXFLOW_GITHUB_OIDC_REPOSITORY": "pirateal/MatrixFlow",
        "MATRIXFLOW_GITHUB_OIDC_REPOSITORY_ID": "123456",
        "MATRIXFLOW_GITHUB_OIDC_REF": "refs/heads/matrixflow-service-desktop-v1",
        "MATRIXFLOW_GITHUB_OIDC_WORKFLOW_REF": "pirateal/MatrixFlow/.github/workflows/matrixflow-service-desktop-independent-mesh.yml@refs/heads/matrixflow-service-desktop-v1",
        "MATRIXFLOW_GITHUB_OIDC_RUN_ID": "987654321",
        "MATRIXFLOW_GITHUB_OIDC_RUN_ATTEMPT": "1",
        "MATRIXFLOW_GITHUB_OIDC_RUNNER_ENVIRONMENT": "github-hosted",
    }
    for key, value in values.items():
        monkeypatch.setenv(key, value)
    return {
        "iss": github_oidc.ISSUER,
        "aud": "matrixflow-service-desktop-mesh-v1:ci-x86_64",
        "sub": "repo:pirateal/MatrixFlow:ref:refs/heads/matrixflow-service-desktop-v1",
        "repository": "pirateal/MatrixFlow",
        "repository_id": "123456",
        "ref": "refs/heads/matrixflow-service-desktop-v1",
        "workflow_ref": values["MATRIXFLOW_GITHUB_OIDC_WORKFLOW_REF"],
        "run_id": "987654321",
        "run_attempt": "1",
        "runner_environment": "github-hosted",
        "event_name": "push",
        "repository_visibility": "public",
    }


def test_accepts_oidc_for_exact_worker_run(monkeypatch):
    claims = configure_expected_run(monkeypatch)
    monkeypatch.setattr(github_oidc, "_jwks_client", lambda: FakeJwkClient())
    def fake_decode(token, key, algorithms, audience, issuer, **kwargs):
        if claims.get("aud") != audience or claims.get("iss") != issuer:
            raise github_oidc.jwt.InvalidTokenError("audience or issuer mismatch")
        return claims
    monkeypatch.setattr(github_oidc.jwt, "decode", fake_decode)
    token = "x." + ("a" * 180) + ".y"
    assert github_oidc.validate_github_actions_token(token, "ci-x86_64") == claims


@pytest.mark.parametrize("worker_id", ["ci-aarch64", "unlisted-worker"])
def test_worker_identity_is_bound_to_oidc_audience_and_allowlist(monkeypatch, worker_id):
    claims = configure_expected_run(monkeypatch)
    monkeypatch.setattr(github_oidc, "_jwks_client", lambda: FakeJwkClient())
    def fake_decode(token, key, algorithms, audience, issuer, **kwargs):
        if claims.get("aud") != audience or claims.get("iss") != issuer:
            raise github_oidc.jwt.InvalidTokenError("audience or issuer mismatch")
        return claims
    monkeypatch.setattr(github_oidc.jwt, "decode", fake_decode)
    token = "x." + ("a" * 180) + ".y"
    with pytest.raises(github_oidc.GitHubOIDCError):
        github_oidc.validate_github_actions_token(token, worker_id)


def test_rejects_token_from_another_run(monkeypatch):
    claims = configure_expected_run(monkeypatch)
    claims["run_id"] = "another-run"
    monkeypatch.setattr(github_oidc, "_jwks_client", lambda: FakeJwkClient())
    def fake_decode(token, key, algorithms, audience, issuer, **kwargs):
        if claims.get("aud") != audience or claims.get("iss") != issuer:
            raise github_oidc.jwt.InvalidTokenError("audience or issuer mismatch")
        return claims
    monkeypatch.setattr(github_oidc.jwt, "decode", fake_decode)
    token = "x." + ("a" * 180) + ".y"
    with pytest.raises(github_oidc.GitHubOIDCError, match="run_id"):
        github_oidc.validate_github_actions_token(token, "ci-x86_64")


def test_rejects_unapproved_workflow_ref(monkeypatch):
    claims = configure_expected_run(monkeypatch)
    claims["workflow_ref"] = "pirateal/MatrixFlow/.github/workflows/other.yml@refs/heads/main"
    monkeypatch.setattr(github_oidc, "_jwks_client", lambda: FakeJwkClient())
    def fake_decode(token, key, algorithms, audience, issuer, **kwargs):
        if claims.get("aud") != audience or claims.get("iss") != issuer:
            raise github_oidc.jwt.InvalidTokenError("audience or issuer mismatch")
        return claims
    monkeypatch.setattr(github_oidc.jwt, "decode", fake_decode)
    token = "x." + ("a" * 180) + ".y"
    with pytest.raises(github_oidc.GitHubOIDCError, match="workflow_ref"):
        github_oidc.validate_github_actions_token(token, "ci-x86_64")


def test_rejects_non_public_repo_or_wrong_event(monkeypatch):
    claims = configure_expected_run(monkeypatch)
    claims["event_name"] = "pull_request"
    monkeypatch.setattr(github_oidc, "_jwks_client", lambda: FakeJwkClient())
    def fake_decode(token, key, algorithms, audience, issuer, **kwargs):
        if claims.get("aud") != audience or claims.get("iss") != issuer:
            raise github_oidc.jwt.InvalidTokenError("audience or issuer mismatch")
        return claims
    monkeypatch.setattr(github_oidc.jwt, "decode", fake_decode)
    token = "x." + ("a" * 180) + ".y"
    with pytest.raises(github_oidc.GitHubOIDCError, match="event"):
        github_oidc.validate_github_actions_token(token, "ci-x86_64")

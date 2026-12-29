"""Run-scoped test credentials for the disposable hosted-runner BBS fabric."""
from __future__ import annotations

import hashlib


def ci_token(run_id: str, commit_sha: str, principal: str) -> str:
    """Deterministic only for one CI run, commit and named test principal.

    Never use this function as a production credential issuer.
    """
    raw = f"matrix-bbs-ci-v1:{run_id}:{commit_sha}:{principal}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()

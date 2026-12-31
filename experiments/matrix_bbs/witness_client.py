"""Fail-closed HTTP client for the MatrixFlow controller witness."""
from __future__ import annotations

import json
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


class WitnessClient:
    def __init__(self, base_url: str, shared_secret: str, timeout: float = 5.0):
        if not base_url.startswith("https://") and not base_url.startswith("http://127.0.0.1"):
            raise ValueError("WITNESS_URL_MUST_USE_HTTPS")
        if len(shared_secret) < 32:
            raise ValueError("WITNESS_SECRET_TOO_SHORT")
        self.base_url = base_url.rstrip("/")
        self.shared_secret = shared_secret
        self.timeout = float(timeout)

    def _request(self, method: str, path: str, payload: dict | None = None) -> dict:
        data = json.dumps(payload or {}).encode() if payload is not None else None
        request = Request(self.base_url + path, data=data, method=method, headers={
            "Authorization": "Bearer " + self.shared_secret,
            "Content-Type": "application/json",
        })
        try:
            with urlopen(request, timeout=self.timeout) as response:
                return json.loads(response.read())
        except HTTPError as exc:
            try:
                message = json.loads(exc.read()).get("error", "WITNESS_HTTP_ERROR")
            except Exception:
                message = "WITNESS_HTTP_ERROR"
            raise PermissionError(message) from exc
        except (URLError, TimeoutError, OSError) as exc:
            raise RuntimeError("WITNESS_UNAVAILABLE") from exc

    def claim(self, owner_id: str, lease_seconds: int = 15) -> dict:
        return self._request("POST", "/v1/claim",
                             {"owner_id": owner_id, "lease_seconds": lease_seconds})

    def renew(self, owner_id: str, epoch: int, lease_token: str,
              lease_seconds: int = 15) -> dict:
        return self._request("POST", "/v1/renew", {
            "owner_id": owner_id, "epoch": epoch, "lease_token": lease_token,
            "lease_seconds": lease_seconds,
        })

    def validate(self, owner_id: str, epoch: int, lease_token: str) -> bool:
        return self._request("POST", "/v1/validate", {
            "owner_id": owner_id, "epoch": epoch, "lease_token": lease_token,
        }).get("valid") is True

    def status(self) -> dict:
        return self._request("GET", "/v1/status")

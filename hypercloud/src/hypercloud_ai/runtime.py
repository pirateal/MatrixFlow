"""OpenAI-compatible client for a locally hosted CPU-only llama.cpp server."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from urllib.parse import urlparse


class LocalModelError(RuntimeError):
    pass


class LocalChatClient:
    """Minimal stdlib client; defaults to localhost and never selects a GPU.

    Start llama.cpp with --n-gpu-layers 0. This client deliberately refuses
    non-loopback endpoints unless allow_remote=True is explicitly supplied.
    """

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8080/v1",
        *,
        timeout: float = 120.0,
        allow_remote: bool = False,
    ):
        parsed = urlparse(base_url)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise ValueError("base_url must be an absolute HTTP(S) URL")
        if parsed.username or parsed.password:
            raise ValueError("credentials must not be embedded in base_url")
        if not allow_remote and parsed.hostname not in {"127.0.0.1", "::1", "localhost"}:
            raise ValueError("remote model endpoints require explicit allow_remote=True")
        if not 1 <= timeout <= 900:
            raise ValueError("timeout must be between 1 and 900 seconds")
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def chat(self, messages: list[dict], *, tools: list[dict] | None = None,
             model: str = "local-model") -> dict:
        payload = {"model": model, "messages": messages, "temperature": 0.2}
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        request = urllib.request.Request(
            self.base_url + "/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                result = json.loads(response.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise LocalModelError(f"local model request failed: {exc}") from exc
        try:
            return result["choices"][0]["message"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LocalModelError("model server returned an invalid chat response") from exc

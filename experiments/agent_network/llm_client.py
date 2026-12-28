"""Small stdlib client for llama.cpp's OpenAI-compatible chat endpoint.

This module sends prompts and tool schemas, but never executes returned tools.
Use parse_openai_tool_calls() and MatrixFlow policy as a separate authorization
step before any dispatch.
"""
from __future__ import annotations

import json
from typing import Any, Dict, Mapping, Optional
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from tool_calls import ToolCall, ToolRegistry, parse_openai_tool_calls


class ModelClientError(RuntimeError):
    """Transport or response error from the local inference server."""


class OpenAICompatibleClient:
    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8080",
        api_key: Optional[str] = None,
        timeout_seconds: int = 120,
        max_response_bytes: int = 2 * 1024 * 1024,
    ):
        parsed = urlsplit(base_url)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise ValueError("base_url must be an absolute HTTP(S) URL")
        if parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ValueError("base_url must not contain credentials, query, or fragment")
        if not 1 <= timeout_seconds <= 600:
            raise ValueError("timeout_seconds outside allowed range")
        if not 1024 <= max_response_bytes <= 16 * 1024 * 1024:
            raise ValueError("max_response_bytes outside allowed range")
        self.endpoint = base_url.rstrip("/") + "/v1/chat/completions"
        self.api_key = api_key
        self.timeout_seconds = timeout_seconds
        self.max_response_bytes = max_response_bytes

    def chat(
        self,
        messages: list[Mapping[str, Any]],
        tools: Optional[list[Mapping[str, Any]]] = None,
        tool_choice: str = "auto",
        temperature: float = 0.2,
        max_tokens: int = 1024,
    ) -> Dict[str, Any]:
        if not isinstance(messages, list) or not messages:
            raise ValueError("messages must be a non-empty list")
        if tool_choice not in ("auto", "none", "required"):
            raise ValueError("unsupported tool_choice")
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or not 1 <= max_tokens <= 32768:
            raise ValueError("max_tokens outside allowed range")
        if not isinstance(temperature, (int, float)) or isinstance(temperature, bool) or not 0 <= temperature <= 2:
            raise ValueError("temperature outside allowed range")
        body = {
            "messages": [dict(message) for message in messages],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }
        if tools is not None:
            body["tools"] = [dict(tool) for tool in tools]
            body["tool_choice"] = tool_choice
        encoded = json.dumps(body, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self.api_key:
            headers["Authorization"] = "Bearer " + self.api_key
        request = Request(self.endpoint, data=encoded, headers=headers, method="POST")
        try:
            with urlopen(request, timeout=self.timeout_seconds) as response:
                raw = response.read(self.max_response_bytes + 1)
        except HTTPError as exc:
            raise ModelClientError("inference server returned HTTP %s" % exc.code) from exc
        except (URLError, TimeoutError, OSError) as exc:
            raise ModelClientError("could not reach inference server: %s" % exc) from exc
        if len(raw) > self.max_response_bytes:
            raise ModelClientError("inference response exceeds configured size limit")
        try:
            decoded = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ModelClientError("inference server returned invalid JSON") from exc
        if not isinstance(decoded, dict) or not isinstance(decoded.get("choices"), list) or not decoded["choices"]:
            raise ModelClientError("inference response has no choices")
        return decoded

    def chat_with_validated_tools(
        self,
        messages: list[Mapping[str, Any]],
        tools: list[Mapping[str, Any]],
        registry: ToolRegistry,
        **kwargs: Any,
    ) -> tuple[Dict[str, Any], list[ToolCall]]:
        response = self.chat(messages, tools=tools, **kwargs)
        try:
            calls = parse_openai_tool_calls(response, registry)
        except (TypeError, ValueError) as exc:
            raise ModelClientError("model returned an invalid tool call: %s" % exc) from exc
        return response, calls

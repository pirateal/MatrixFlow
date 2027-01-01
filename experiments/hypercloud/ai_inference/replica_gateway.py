"""Bounded OpenAI-compatible gateway over observed Hypercloud model replicas.

The gateway owns no worker registry or persistent state. Callers supply live
replica observations and endpoint addresses from the existing control plane.
Only private/loopback endpoints are accepted; model tool calls are returned as
data and are never executed here.
"""
from __future__ import annotations

import ipaddress
import json
import socket
import time
from typing import Any, Mapping
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from .inference_router import select_replica


class GatewayError(RuntimeError):
    """Invalid request, unavailable replica, or inference transport failure."""


def _private_endpoint(value: str) -> str:
    if not isinstance(value, str) or len(value) > 512:
        raise GatewayError("replica endpoint must be a bounded URL")
    parsed = urlsplit(value)
    try:
        port = parsed.port
    except ValueError as exc:
        raise GatewayError("replica endpoint contains an invalid port") from exc
    if parsed.scheme not in ("http", "https") or not parsed.hostname or port is None:
        raise GatewayError("replica endpoint must be an absolute HTTP(S) URL with a port")
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise GatewayError("replica endpoint must not contain credentials, query, or fragment")
    host = parsed.hostname
    if host.lower() == "localhost":
        pass
    else:
        try:
            address = ipaddress.ip_address(host)
        except ValueError as exc:
            raise GatewayError("replica endpoint must use a private IP or localhost") from exc
        if (address.is_unspecified or address.is_multicast or address.is_reserved
                or not (address.is_private or address.is_loopback or address.is_link_local)):
            raise GatewayError("public or non-routable replica endpoints are not permitted")
    return value.rstrip("/")


class ReplicaGateway:
    """Select a ready replica and forward one bounded chat-completion request."""

    def __init__(self, manifest: Mapping[str, Any], *, timeout_seconds: int = 120,
                 max_request_bytes: int = 1024 * 1024,
                 max_response_bytes: int = 4 * 1024 * 1024):
        if isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, int) or not 1 <= timeout_seconds <= 600:
            raise ValueError("timeout_seconds must be in range 1..600")
        if isinstance(max_request_bytes, bool) or not isinstance(max_request_bytes, int) or not 1024 <= max_request_bytes <= 4 * 1024 * 1024:
            raise ValueError("max_request_bytes must be in range 1 KiB..4 MiB")
        if isinstance(max_response_bytes, bool) or not isinstance(max_response_bytes, int) or not 1024 <= max_response_bytes <= 16 * 1024 * 1024:
            raise ValueError("max_response_bytes must be in range 1 KiB..16 MiB")
        self.manifest = dict(manifest)
        self.timeout_seconds = timeout_seconds
        self.max_request_bytes = max_request_bytes
        self.max_response_bytes = max_response_bytes

    def chat(self, request: Mapping[str, Any], replicas: list[Mapping[str, Any]],
             endpoints: Mapping[str, str]) -> dict[str, Any]:
        if not isinstance(request, Mapping):
            raise GatewayError("request must be an object")
        messages = request.get("messages")
        if not isinstance(messages, list) or not 1 <= len(messages) <= 128:
            raise GatewayError("messages must contain 1..128 entries")
        normalized_messages = []
        for message in messages:
            if not isinstance(message, Mapping):
                raise GatewayError("each message must be an object")
            role, content = message.get("role"), message.get("content")
            tool_calls = message.get("tool_calls")
            if role not in ("system", "user", "assistant", "tool"):
                raise GatewayError("messages require an allowed role")
            if not isinstance(content, str) and not (
                    role == "assistant" and content is None
                    and isinstance(tool_calls, list) and 1 <= len(tool_calls) <= 32):
                raise GatewayError("message content must be text (or null for assistant tool calls)")
            if isinstance(content, str) and len(content.encode("utf-8")) > 256 * 1024:
                raise GatewayError("individual message exceeds 256 KiB")
            normalized = {"role": role, "content": content}
            for optional in ("name", "tool_call_id", "tool_calls"):
                if optional in message:
                    normalized[optional] = message[optional]
            normalized_messages.append(normalized)

        max_tokens = request.get("max_tokens", 512)
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or not 1 <= max_tokens <= 4096:
            raise GatewayError("max_tokens must be in range 1..4096")
        temperature = request.get("temperature", 0.2)
        if isinstance(temperature, bool) or not isinstance(temperature, (int, float)) or not 0 <= temperature <= 2:
            raise GatewayError("temperature must be in range 0..2")
        payload: dict[str, Any] = {
            "messages": normalized_messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": False,
        }
        tools = request.get("tools")
        if tools is not None:
            if not isinstance(tools, list) or len(tools) > 32 or any(not isinstance(item, Mapping) for item in tools):
                raise GatewayError("tools must be a list of at most 32 schema objects")
            payload["tools"] = [dict(item) for item in tools]
            payload["tool_choice"] = request.get("tool_choice", "auto")
            if payload["tool_choice"] not in ("auto", "none", "required"):
                raise GatewayError("unsupported tool_choice")
        encoded = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        if len(encoded) > self.max_request_bytes:
            raise GatewayError("request exceeds configured size limit")

        selected = select_replica(self.manifest, replicas)
        endpoint = endpoints.get(selected["worker_id"])
        if endpoint is None:
            raise GatewayError("selected replica has no registered service endpoint")
        base = _private_endpoint(endpoint)
        url = base + "/v1/chat/completions"
        outbound = Request(url, data=encoded, headers={
            "Content-Type": "application/json", "Accept": "application/json",
        }, method="POST")
        started = time.perf_counter()
        try:
            with urlopen(outbound, timeout=self.timeout_seconds) as response:
                raw = response.read(self.max_response_bytes + 1)
        except HTTPError as exc:
            raise GatewayError("replica returned HTTP %d" % exc.code) from exc
        except (URLError, TimeoutError, OSError, socket.error) as exc:
            raise GatewayError("selected replica could not be reached") from exc
        if len(raw) > self.max_response_bytes:
            raise GatewayError("replica response exceeds configured size limit")
        try:
            decoded = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise GatewayError("replica returned invalid JSON") from exc
        if not isinstance(decoded, dict) or not isinstance(decoded.get("choices"), list) or not decoded["choices"]:
            raise GatewayError("replica response contains no choices")
        return {
            "response": decoded,
            "routing": {
                "worker_id": selected["worker_id"],
                "model_id": selected["model_id"],
                "model_sha256": selected["model_sha256"],
                "runtime": selected["runtime"],
                "architecture": selected["architecture"],
                "elapsed_seconds": round(time.perf_counter() - started, 6),
            },
        }

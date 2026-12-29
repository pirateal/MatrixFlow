#!/usr/bin/env python3
"""Sanitized telemetry/capability bridge for the MatrixFlow operations console.

This service is deliberately read-only. It exposes allowlisted worker and
AI-service metadata from a trusted local snapshot; it never runs commands or
proxies inference/audio payloads. Bind to loopback and use a private,
authenticated controller for operator actions.
"""
from __future__ import annotations
import argparse
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ALLOWED_STATES = {"ACTIVE", "STANDBY", "REPLICA", "OFFLINE", "DRAINING", "PREPARING"}
MODEL_STATES = {"ONLINE", "OFFLINE", "DEGRADED", "STARTING"}
MEDIA_KINDS = {"stt", "tts"}
MAX_SNAPSHOT_BYTES = 1_000_000

def _bounded_text(value: object, default: str, limit: int = 96) -> str:
    return str(value if value is not None else default)[:limit]

def _bounded_int(value: object, default: int, low: int, high: int) -> int:
    try:
        return max(low, min(high, int(value)))
    except (TypeError, ValueError, OverflowError):
        return default

def _string_list(value: object, allowed: set[str] | None = None, limit: int = 16) -> list[str]:
    if not isinstance(value, list):
        return []
    out = []
    for item in value[:limit]:
        text = str(item)[:32]
        if text and (allowed is None or text in allowed) and text not in out:
            out.append(text)
    return out

def sanitize(raw: object) -> dict:
    if not isinstance(raw, dict):
        raise ValueError("snapshot must be an object")
    workers = []
    for item in raw.get("workers", []):
        if not isinstance(item, dict):
            continue
        state = str(item.get("state", "OFFLINE")).upper()
        if state not in ALLOWED_STATES:
            state = "OFFLINE"
        workers.append({
            "id": _bounded_text(item.get("id"), "worker-unknown", 64),
            "role": _bounded_text(item.get("role"), "worker", 32),
            "arch": _bounded_text(item.get("arch"), "unknown", 32),
            "state": state,
            "cpu": _bounded_int(item.get("cpu"), 0, 0, 100),
            "mem": _bounded_int(item.get("mem"), 0, 0, 100),
        })
    flows = []
    for item in raw.get("flows", []):
        if not isinstance(item, dict):
            continue
        try:
            rate = float(item.get("rate_mbps", 0))
        except (TypeError, ValueError, OverflowError):
            rate = 0.0
        flows.append({
            "source": _bounded_text(item.get("source"), "", 64),
            "destination": _bounded_text(item.get("destination"), "", 64),
            "channel": _bounded_text(item.get("channel"), "data", 32),
            "rate_mbps": max(0.0, min(1_000_000.0, rate)),
        })

    models = []
    for item in raw.get("models", []):
        if not isinstance(item, dict):
            continue
        state = str(item.get("state", "OFFLINE")).upper()
        if state not in MODEL_STATES:
            state = "OFFLINE"
        models.append({
            "id": _bounded_text(item.get("id"), "model-unknown", 64),
            "worker_id": _bounded_text(item.get("worker_id"), "unknown", 64),
            "provider": _bounded_text(item.get("provider"), "openai-compatible", 32),
            "model": _bounded_text(item.get("model"), "unknown", 128),
            "protocol": _bounded_text(item.get("protocol"), "chat-completions", 32),
            "quantization": _bounded_text(item.get("quantization"), "unknown", 32),
            "modalities": _string_list(item.get("modalities"), {"text", "image", "audio"}, 3),
            "tool_calling": bool(item.get("tool_calling", False)),
            "context_tokens": _bounded_int(item.get("context_tokens"), 0, 0, 10_000_000),
            "state": state,
        })

    audio_services = []
    for item in raw.get("audio_services", []):
        if not isinstance(item, dict):
            continue
        kind = str(item.get("kind", "")).lower()
        if kind not in MEDIA_KINDS:
            continue
        state = str(item.get("state", "OFFLINE")).upper()
        if state not in MODEL_STATES:
            state = "OFFLINE"
        audio_services.append({
            "id": _bounded_text(item.get("id"), "audio-unknown", 64),
            "worker_id": _bounded_text(item.get("worker_id"), "unknown", 64),
            "kind": kind,
            "model": _bounded_text(item.get("model"), "unknown", 128),
            "languages": _string_list(item.get("languages"), None, 16),
            "sample_rate_hz": _bounded_int(item.get("sample_rate_hz"), 0, 0, 384000),
            "state": state,
        })

    return {
        "generated_at": _bounded_text(raw.get("generated_at"), "", 64),
        "workers": workers[:256],
        "links_count": _bounded_int(raw.get("links_count"), 0, 0, 4096),
        "services_count": _bounded_int(raw.get("services_count"), 0, 0, 1024),
        "handover_state": _bounded_text(raw.get("handover_state"), "IDLE", 32),
        "flows": flows[:1024],
        "models": models[:128],
        "audio_services": audio_services[:128],
    }

class Handler(BaseHTTPRequestHandler):
    snapshot = Path(os.environ.get("MATRIXFLOW_STATUS_FILE", "/var/lib/matrixflow/status.json"))
    def _snapshot(self):
        if not self.snapshot.exists():
            raise FileNotFoundError
        if self.snapshot.stat().st_size > MAX_SNAPSHOT_BYTES:
            raise ValueError("snapshot too large")
        raw = json.loads(self.snapshot.read_text(encoding="utf-8"))
        return sanitize(raw)
    def _send_json(self, status: int, payload: dict):
        body = json.dumps(payload, separators=(",", ":")).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)
    def do_GET(self):
        if self.path == "/healthz":
            self._send_json(200, {"ok": True})
            return
        if self.path not in {"/api/v1/status", "/api/v1/capabilities"}:
            self._send_json(404, {"error": "not found"})
            return
        try:
            snapshot = self._snapshot()
            if self.path == "/api/v1/capabilities":
                self._send_json(200, {
                    "generated_at": snapshot["generated_at"],
                    "models": snapshot["models"],
                    "audio_services": snapshot["audio_services"],
                })
            else:
                self._send_json(200, snapshot)
        except FileNotFoundError:
            self._send_json(503, {"error": "telemetry snapshot not yet available"})
        except (ValueError, TypeError, OSError, json.JSONDecodeError):
            self._send_json(503, {"error": "invalid telemetry snapshot"})
    def log_message(self, *_):
        return

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    if args.host not in {"127.0.0.1", "::1", "localhost"}:
        parser.error("telemetry agent must bind to loopback; use a private authenticated proxy")
    ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()

if __name__ == "__main__":
    main()

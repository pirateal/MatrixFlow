#!/usr/bin/env python3
"""Tests for the MatrixFlow public API ingress watchdog."""
import json
from api_ingress_watchdog import endpoint_from_line, probe_public_api, write_state


class Response:
    status = 200
    def __init__(self, payload):
        self.payload = json.dumps(payload).encode()
    def __enter__(self):
        return self
    def __exit__(self, *args):
        return False
    def read(self):
        return self.payload


def test_endpoint_parser():
    assert endpoint_from_line("Quick Tunnel: https://raw-curtis.trycloudflare.com") == "https://raw-curtis.trycloudflare.com"
    assert endpoint_from_line("no URL") is None
    assert endpoint_from_line("https://not-cloudflare.example") is None


def test_public_probe():
    calls = []
    def opener(request, timeout=5):
        calls.append(request.full_url)
        if request.full_url.endswith("/health"):
            return Response({"ok": True, "loaded": True})
        return Response({"data": [{"id": str(i)} for i in range(9)]})
    result = probe_public_api("https://example.trycloudflare.com", opener=opener)
    assert result == {"health": "pass", "models": 9}
    assert calls == [
        "https://example.trycloudflare.com/health",
        "https://example.trycloudflare.com/v1/models",
    ]


def test_probe_rejects_bad_health_and_catalogue():
    def bad_health(request, timeout=5):
        return Response({"ok": False})
    try:
        probe_public_api("https://example.trycloudflare.com", opener=bad_health)
    except RuntimeError as exc:
        assert "health" in str(exc)
    else:
        raise AssertionError("accepted unhealthy public API")

    def bad_catalogue(request, timeout=5):
        return Response({"ok": True} if request.full_url.endswith("/health") else {"data": []})
    try:
        probe_public_api("https://example.trycloudflare.com", opener=bad_catalogue)
    except RuntimeError as exc:
        assert "nine-model" in str(exc)
    else:
        raise AssertionError("accepted incomplete public model catalogue")


def test_state_publication(tmp_path):
    state = tmp_path / "state.json"
    write_state(state, generation=2, status="ready", url="https://example.trycloudflare.com")
    payload = json.loads(state.read_text())
    assert payload["generation"] == 2 and payload["status"] == "ready"
    assert payload["url"] == "https://example.trycloudflare.com"


if __name__ == "__main__":
    test_endpoint_parser()
    test_public_probe()
    test_probe_rejects_bad_health_and_catalogue()
    import tempfile
    from pathlib import Path
    with tempfile.TemporaryDirectory() as d:
        class Tmp:
            pass
        p = Path(d) / "state.json"
        write_state(p, generation=2, status="ready", url="https://example.trycloudflare.com")
        assert json.loads(p.read_text())["generation"] == 2
    print("API_INGRESS_WATCHDOG_TESTS_PASS")
